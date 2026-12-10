"""Predict with a mini_trainer release: image -> trunk (ONNX) -> head (safetensors) -> every rank.

This file is copied into each release as ``predict.py`` and imports nothing from mini_trainer, so a
release runs with ``pip install onnxruntime numpy pillow safetensors``:

    python predict.py photo.jpg more.jpg --top 3            # the default head
    python predict.py photos/ --csv predictions.csv          # a folder (recursive), top-1 per rank in a CSV
    python predict.py photos/ --taxa my_taxa.txt             # answer only among these taxa (one per line)
    python predict.py photo.jpg --head moths --trunk trunk_fp16.onnx
    python predict.py crops/ --framing square               # pad to a square instead of the release's framing
    python predict.py photo.jpg --backoff                    # also the finest rank it is confident about

    from predict import Release, restrict
    release = Release("path/to/release")
    results = release.predict(["photo.jpg"], top=3)        # per image: {rank: [(label, probability), ...]}
    head, missing = restrict(release.head, ["Noctuidae", "Agrotis segetum"])
    results = release.predict(["photo.jpg"], head=head)    # renormalised over the listed taxa
    features, embedding = release.embed(["photo.jpg"])      # embedding: L2-normalised, cosine = dot product
    results = release.predict(["photo.jpg"], backoff=True)  # adds "backoff": (rank or None, label, probability)

A release splits the model in two. The **trunk** maps a square uint8 image to ``features`` (what the
classifier reads) and ``embedding`` (the default head's normalised embedding). A **head** is a safetensors
file: an optional hidden layer, one unit prototype per class with a learned magnitude ``g`` and bias
``b``, and the parent of every class at each rank. :func:`score` reproduces mini_trainer's normalised
head exactly: ``logit = sqrt(D - 2) * asin(clamp(g * cos)) + b`` (or ``g * sqrt(D - 2) * asin(clamp(cos)) + b``
when the head was trained with ``magnitude_after_angle``), and each coarser rank is the logsumexp of
its children, so ``softmax`` of any rank is that rank's marginal probability.

A head may come with **back-off thresholds** (``heads/<head>.backoff.safetensors``, :func:`load_backoff`): one per
taxon and rank. The back-off answer is the first rank, finest first, whose top taxon's probability reaches that taxon's
threshold (:func:`back_off_logits` on what :func:`score` returns); when no rank does, rank -1 and the coarsest rank's
top taxon.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

EPS = 1e-7  # mini_trainer's cosine clamp: cos in [-1 + EPS, 1 - EPS]


# --------------------------------------------------------------------------------------- preprocessing
FRAMINGS = {
    "crop": "the largest centred square; cuts the ends of the long side (mini_trainer's own evaluation read)",
    "margin": "a margin of 25% of the width and height on every side, in the colour of the image's border, then the "
    "largest centred square (keeps the whole subject)",
    "square": "the short side padded to a square with the colour of the image's border (keeps the whole subject)",
}


def border_colour(pixels: np.ndarray) -> tuple[int, ...]:
    """Mean colour of the outer 2-pixel ring of an HWC uint8 image, rounded per channel."""
    ring = np.ones(pixels.shape[:2], dtype=bool)
    ring[2:-2, 2:-2] = False
    return tuple(int(round(float(c))) for c in pixels[ring].mean(0))


def frame(image: Image.Image, framing: str = "crop") -> Image.Image:
    """The image before the square read: unchanged for ``crop``; padded with its border colour for ``margin``
    (``ceil(0.25 * height)`` rows above and below, ``ceil(0.25 * width)`` columns left and right) and ``square``
    (the short side padded to the long one, the odd pixel after)."""
    if framing == "crop":
        return image
    if framing not in FRAMINGS:
        raise ValueError(f"framing must be one of {', '.join(FRAMINGS)}, not {framing!r}")
    pixels = np.asarray(image)
    height, width = pixels.shape[:2]
    if framing == "margin":
        y, x = int(np.ceil(height * 0.25)), int(np.ceil(width * 0.25))
        pad = ((y, y), (x, x))
    else:
        d = abs(height - width)
        pad = ((d // 2, d - d // 2), (0, 0)) if height < width else ((0, 0), (d // 2, d - d // 2))
    fill = border_colour(pixels)
    channels = [np.pad(pixels[..., c], pad, constant_values=f) for c, f in enumerate(fill)]
    return Image.fromarray(np.stack(channels, axis=-1))


def read_square(path: str | Path, size: int, framing: str = "crop") -> np.ndarray:
    """The largest centred square of an image, resized to ``size`` with PIL bilinear; uint8 ``[3, size, size]``.

    With ``framing="crop"``, identical to mini_trainer's evaluation reader (``read_square_crop`` at the
    centre): the same crop box, including its rounding, and the same PIL filter. ``margin`` and ``square``
    pad the image first (:func:`frame`). EXIF orientation is not applied. The rest of the preprocessing
    (resampling to the model size and normalisation) is inside the trunk graph.
    """
    with Image.open(path) as image:
        image = frame(image.convert("RGB"), framing)
    width, height = image.size
    side = int((width / size if width / size < height / size else height / size) * size)
    left, top = int(0.5 * (width - side)), int(0.5 * (height - side))
    image = image.crop((left, top, left + side, top + side)).resize((size, size), Image.Resampling.BILINEAR)
    return np.ascontiguousarray(np.asarray(image).transpose(2, 0, 1))


# ------------------------------------------------------------------------------------------------- head
@dataclass
class Head:
    """One classification head: optional hidden layer, unit prototypes, magnitudes, biases and the tree."""

    direction: np.ndarray  # [C, D] unit rows
    magnitude: np.ndarray  # [C] learned row norm g
    bias: np.ndarray  # [C]
    parents: list[np.ndarray]  # parents[k][i]: index at rank k + 1 of node i at rank k
    ranks: list[str]
    labels: list[list[str]] | None = None  # labels[k][i]: name of node i at rank k
    hidden_weight: np.ndarray | None = None  # [D, F]
    hidden_bias: np.ndarray | None = None
    magnitude_after_angle: bool = False
    sizes: list[int] = field(default_factory=list)  # nodes per rank
    hidden_activation: str = "leaky_relu"  # or "none": a linear hidden layer

    def __post_init__(self):
        if not self.sizes:
            self.sizes = [len(self.direction)] + [int(p.max()) + 1 for p in self.parents]


def load_head(path: str | Path, labels: str | Path | None = None, prefix: str = "") -> Head:
    """Read a head written by ``mt_release`` (and its labels JSON, when given).

    ``prefix="head."`` reads the head out of the combined ``model.safetensors``.
    """
    from safetensors import safe_open

    with safe_open(str(path), framework="numpy") as handle:
        meta = json.loads(handle.metadata()["mini_trainer_head"])
        tensors = {key.removeprefix(prefix): handle.get_tensor(key) for key in handle.keys() if key.startswith(prefix)}
    names = json.loads(Path(labels).read_text())["labels"] if labels else None
    return Head(
        direction=tensors["direction"],
        magnitude=tensors["magnitude"],
        bias=tensors["bias"],
        parents=[tensors[f"parent.{k}"] for k in range(len(meta["ranks"]) - 1)],
        ranks=meta["ranks"],
        labels=names,
        hidden_weight=tensors.get("hidden.weight"),
        hidden_bias=tensors.get("hidden.bias"),
        magnitude_after_angle=meta["magnitude_after_angle"],
        sizes=meta["sizes"],
        hidden_activation=meta.get("hidden_activation", "leaky_relu"),
    )


def subset(head: Head, rows) -> Head:
    """The head restricted to some classes of its first rank (a species list), as mini_trainer's class masks do.

    Coarser ranks keep only the nodes that still have a class below them; ``labels`` follow, so outputs
    stay named. ``rows`` are indices into the first rank (sorted on the way in).
    """
    keep = [np.unique(np.asarray(rows, dtype=np.int64))]
    parents = []
    for parent in head.parents:
        nodes, inverse = np.unique(parent[keep[-1]], return_inverse=True)
        parents.append(inverse.astype(np.int64))
        keep.append(nodes)
    rows = keep[0]
    return Head(
        direction=head.direction[rows],
        magnitude=head.magnitude[rows],
        bias=head.bias[rows],
        parents=parents,
        ranks=head.ranks,
        labels=None if head.labels is None else [[names[i] for i in idx] for names, idx in zip(head.labels, keep)],
        hidden_weight=head.hidden_weight,
        hidden_bias=head.hidden_bias,
        magnitude_after_angle=head.magnitude_after_angle,
        hidden_activation=head.hidden_activation,
    )


def taxon_rows(head: Head, taxa) -> tuple[np.ndarray, list[str]]:
    """Rows of the finest rank under any of ``taxa``, and the taxa the head cannot name.

    A taxon is a name at any rank ("Noctuidae", "Agrotis", "Agrotis segetum"): spaces become underscores and case
    is ignored. It matches a label, or a label's last "|" part when labels are lineages ("Animalia|...|Agrotis").
    A name containing "|" is a whole lineage ("Plantae|Tracheophyta"), for a name used in two kingdoms.
    """
    if head.labels is None:
        raise ValueError("the head has no labels: load it with its labels JSON")
    names = [t.strip().replace(" ", "_").lower() for t in taxa]
    wanted, found = set(names), set()
    keep = np.zeros(head.sizes[0], dtype=bool)
    node = np.arange(head.sizes[0])  # each row's ancestor at the current rank
    for k, labels in enumerate(head.labels):
        hits = np.zeros(len(labels), dtype=bool)
        for i, label in enumerate(labels):
            label = label.lower()
            for key in {label, label.rsplit("|", 1)[-1]} & wanted:
                hits[i] = True
                found.add(key)
        if k:
            node = head.parents[k - 1][node]
        keep |= hits[node]
    return np.flatnonzero(keep), [t for t, n in zip(taxa, names) if n not in found]


def restrict(head: Head, taxa) -> tuple[Head, list[str]]:
    """The head restricted to ``taxa`` (species, or whole genera, families...; see :func:`taxon_rows`) and the taxa it
    cannot name. Softmax then renormalises over the listed taxa, so the model can only answer one of them."""
    rows, missing = taxon_rows(head, taxa)
    if not len(rows):
        raise ValueError("none of the taxa is in the head")
    return subset(head, rows), missing


def zscore(cosine: np.ndarray, dim: int) -> np.ndarray:
    """mini_trainer's ``cosine_to_zscore``: ``sqrt(D - 2) * asin(clamp(cosine))``, written as it is there."""
    return (np.arccos(-np.clip(cosine, -1 + EPS, 1 - EPS)) - np.pi / 2) / (1 / (dim - 2) ** 0.5)


def logsumexp_by_parent(logits: np.ndarray, parent: np.ndarray, size: int) -> np.ndarray:
    """``out[:, j] = logsumexp(logits[:, parent == j])``; ``-inf`` for a node without children."""
    order = np.argsort(parent, kind="stable")
    grouped = parent[order]
    starts = np.flatnonzero(np.r_[True, grouped[1:] != grouped[:-1]])
    values = logits[:, order]
    peak = np.maximum.reduceat(values, starts, axis=1)
    total = np.add.reduceat(np.exp(values - np.repeat(peak, np.diff(np.r_[starts, len(grouped)]), axis=1)), starts, axis=1)
    out = np.full((len(logits), size), -np.inf, dtype=logits.dtype)
    out[:, grouped[starts]] = np.log(total) + peak
    return out


def embed_features(features: np.ndarray, head: Head) -> np.ndarray:
    """The head's embedding: hidden layer and its activation (leaky ReLU unless "none") when it has one, then L2
    normalisation."""
    x = features.astype(np.float32)
    if head.hidden_weight is not None:
        x = x @ head.hidden_weight.T + head.hidden_bias
        if head.hidden_activation == "leaky_relu":
            x = np.where(x >= 0, x, np.float32(0.01) * x)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), np.float32(1e-12))


def score(features: np.ndarray, head: Head) -> tuple[np.ndarray, list[np.ndarray]]:
    """Trunk features -> (embedding, logits per rank, finest first)."""
    embedding = embed_features(features, head)
    cosine = embedding @ head.direction.T
    dim = head.direction.shape[1]
    if head.magnitude_after_angle:
        logits = zscore(cosine, dim) * head.magnitude + head.bias
    else:
        logits = zscore(cosine * head.magnitude, dim) + head.bias
    ranks = [logits]
    for parent, size in zip(head.parents, head.sizes[1:]):
        ranks.append(logsumexp_by_parent(ranks[-1], parent, size))
    return embedding, ranks


def softmax(logits: np.ndarray) -> np.ndarray:
    z = np.exp(logits - logits.max(axis=1, keepdims=True))
    return z / z.sum(axis=1, keepdims=True)


@dataclass
class Backoff:
    """Per-taxon thresholds of a head, finest rank first: ``thresholds[r][i]`` for taxon ``i`` at rank ``r`` (``inf``:
    never answered at that taxon). ``info`` is how they were set (calibration data, target precision...)."""

    thresholds: list[np.ndarray]
    info: dict = field(default_factory=dict)


def load_backoff(path: str | Path, sizes: list[int] | None = None) -> Backoff:
    """Read a back-off file written by ``mt_release add-backoff`` (``sizes``: the head's, checked when given)."""
    from safetensors import safe_open

    with safe_open(str(path), framework="numpy") as handle:
        info = json.loads(handle.metadata()["mini_trainer_backoff"])
        thresholds = [handle.get_tensor(f"threshold.{r}") for r in range(len(info["ranks"]))]
    if sizes is not None and [len(t) for t in thresholds] != list(sizes):
        raise ValueError(f"{path}: thresholds for {[len(t) for t in thresholds]} taxa per rank; the head has {list(sizes)}")
    return Backoff(thresholds, info)


def back_off(top: list[np.ndarray], probability: list[np.ndarray], backoff: Backoff) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per image, the first rank ``r`` (finest first) whose top taxon ``top[r]`` has ``probability[r] >= threshold``.

    ``top[r]``, ``probability[r]``: the top taxon at rank ``r`` and its probability, per image. Returns (rank, taxon,
    probability) per image; rank ``-1`` (no rank confident) with the coarsest rank's top taxon and probability.
    """
    rank = np.full(len(top[0]), -1, dtype=np.int64)
    taxon, prob = np.asarray(top[-1], dtype=np.int64).copy(), np.asarray(probability[-1]).copy()
    todo = np.ones(len(rank), dtype=bool)
    for r, (t, p, threshold) in enumerate(zip(top, probability, backoff.thresholds)):
        hit = todo & (p >= threshold[t])
        rank[hit], taxon[hit], prob[hit] = r, t[hit], p[hit]
        todo &= ~hit
    return rank, taxon, prob


def back_off_logits(ranks: list[np.ndarray], backoff: Backoff) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """:func:`back_off` on the logits per rank that :func:`score` returns (each rank's softmax, its top taxon)."""
    probabilities = [softmax(logits) for logits in ranks]
    tops = [p.argmax(axis=1) for p in probabilities]
    return back_off(tops, [p[np.arange(len(p)), t] for p, t in zip(probabilities, tops)], backoff)


# ---------------------------------------------------------------------------------------------- release
def onnx_session(path: str | Path, threads: int | None = None):
    """An onnxruntime session on CUDA when available, else CPU."""
    import onnxruntime as ort

    options = ort.SessionOptions()
    if threads:
        options.intra_op_num_threads = threads
    available = ort.get_available_providers()
    if "CUDAExecutionProvider" in available and hasattr(ort, "preload_dlls"):
        ort.preload_dlls()  # pip-installed CUDA libraries load only this way; without it CUDA falls back to CPU
    # Not get_available_providers() as is: it can list TensorRT first and fall back to CPU silently.
    providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in available]
    return ort.InferenceSession(str(path), options, providers=providers)


@dataclass
class Grouping:
    """A fixed map of a head's finest classes to categories, optionally with a linear head on its finest logits.

    Without ``linear``, a category's probability is the sum of its classes' probabilities. With it, the ``gate``
    category keeps that sum and the other categories share the rest: ``softmax(((logits - mu) / sd) @ weight + bias)
    * (1 - P(gate))``, the linear head's columns in the order of the categories without ``gate``. ``split`` then
    shares the linear head's total over some categories among them in the proportions of their summed probabilities.
    """

    categories: list[str]
    index: np.ndarray  # [C] category of each finest class, in the head's order
    linear: dict[str, np.ndarray] | None = None  # mu, sd [C]; weight [C, K - 1]; bias [K - 1]
    gate: int | None = None  # index of the gate category
    split: list[int] | None = None  # categories whose linear total is shared in the map's proportions


def load_grouping(path: str | Path, labels: list[str]) -> Grouping:
    """A grouping file written by ``mt_release add-grouping``, for a head whose finest labels are ``labels``."""
    data = json.loads(Path(path).read_text())
    if data["labels"] != labels:
        raise ValueError(f"{path}: the grouping was written for other finest labels than its head's")
    linear = gate = None
    if "linear" in data:
        from safetensors import safe_open

        with safe_open(str(Path(path).parent.parent / data["linear"]["file"]), framework="numpy") as handle:
            linear = {key: handle.get_tensor(key) for key in ("mu", "sd", "weight", "bias")}
        gate = data["categories"].index(data["linear"]["gate"])
        split = [data["categories"].index(name) for name in data["linear"].get("split_by_map", [])] or None
    return Grouping(data["categories"], np.asarray(data["index"], dtype=np.int64), linear, gate, split if linear else None)


def group(logits: np.ndarray, grouping: Grouping) -> np.ndarray:
    """Finest-rank logits ``[N, C]`` of the grouping's own (unrestricted) head -> category probabilities ``[N, K]``."""
    probabilities = softmax(logits)
    out = np.zeros((len(logits), len(grouping.categories)), dtype=probabilities.dtype)
    np.add.at(out.T, grouping.index, probabilities.T)
    if grouping.linear is None:
        return out
    linear = grouping.linear
    z = ((logits - linear["mu"]) / linear["sd"]) @ linear["weight"] + linear["bias"]
    summed = out.copy()
    gate = out[:, grouping.gate : grouping.gate + 1]
    rest = [k for k in range(len(grouping.categories)) if k != grouping.gate]
    out[:, rest] = softmax(z) * (1 - gate)
    if grouping.split:
        share = summed[:, grouping.split] / np.maximum(summed[:, grouping.split].sum(1, keepdims=True), 1e-12)
        out[:, grouping.split] = out[:, grouping.split].sum(1, keepdims=True) * share
    return out


class Release:
    """A release folder: ``config.json``, a trunk graph and one or more heads.

    ``framing`` (``crop``, ``margin`` or ``square``; see :data:`FRAMINGS`) defaults to the release's own
    (``config.json`` preprocessing, else ``crop``). A head's groupings (fixed maps of its finest classes to
    categories) are reported next to its ranks.
    """

    def __init__(
        self,
        folder: str | Path,
        head: str | None = None,
        trunk: str | None = None,
        threads: int | None = None,
        framing: str | None = None,
    ):
        self.folder = Path(folder)
        self.config = json.loads((self.folder / "config.json").read_text())
        self.read_size = self.config["preprocessing"]["read_size"]
        self.framing = framing or self.config["preprocessing"].get("framing", "crop")
        if self.framing not in FRAMINGS:
            raise ValueError(f"framing must be one of {', '.join(FRAMINGS)}, not {self.framing!r}")
        self.session = onnx_session(self.folder / (trunk or self.config["trunk"]["onnx"]), threads)
        spec = self.config["heads"][head or self.config["default_head"]]
        self.head = load_head(self.folder / spec["file"], self.folder / spec["labels"])
        self.groupings = {name: load_grouping(self.folder / file, self.head.labels[0]) for name, file in spec.get("groupings", {}).items()}
        self.backoff = load_backoff(self.folder / spec["backoff"], self.head.sizes) if "backoff" in spec else None

    def pixels(self, paths) -> np.ndarray:
        return np.stack([read_square(path, self.read_size, self.framing) for path in paths])

    def embed(self, paths) -> tuple[np.ndarray, np.ndarray]:
        """(features, embedding) from the trunk graph."""
        features, embedding = self.session.run(["features", "embedding"], {"images": self.pixels(paths)})
        return features, embedding

    def predict(self, paths, top: int = 1, head: Head | None = None, backoff: bool = False) -> list[dict]:
        """Top-``top`` (label, probability) per rank, then per grouping, and image; ``head`` overrides the ranks (e.g.
        a :func:`subset`). Groupings always read the release's own head, so a restriction does not change them.

        ``backoff=True`` adds ``"backoff": (rank, label, probability)``, the finest confident rank (:func:`back_off`),
        or ``(None, label, probability)`` with the coarsest rank's top taxon when no rank is confident. The thresholds
        were set on the release's own head, so ``backoff`` with another ``head`` is refused.
        """
        head = head or self.head
        if backoff and self.backoff is None:
            raise ValueError("this release's head has no back-off thresholds")
        if backoff and head is not self.head:
            raise ValueError(
                "back-off thresholds belong to the release's own head; a restricted head changes the probabilities they were set on"
            )
        features, _ = self.embed(paths)
        _, ranks = score(features, head)
        outputs = [(name, softmax(rank), labels) for rank, name, labels in zip(ranks, head.ranks, head.labels or [None] * len(head.ranks))]
        if self.groupings:
            full = ranks[0] if head is self.head else score(features, self.head)[1][0]
            outputs += [(name, group(full, g), g.categories) for name, g in self.groupings.items()]
        results = [{} for _ in paths]
        for name, probabilities, labels in outputs:
            best = np.argsort(-probabilities, axis=1)[:, :top]
            for result, row, index in zip(results, probabilities, best):
                result[name] = [(labels[i] if labels else int(i), float(row[i])) for i in index]
        if backoff:
            for result, r, t, p in zip(results, *back_off_logits(ranks, self.backoff)):
                result["backoff"] = (head.ranks[r] if r >= 0 else None, head.labels[r][t] if head.labels else int(t), float(p))
        return results


def torch_trunk(folder: str | Path, combined: bool = False):
    """The trunk as a PyTorch module from ``trunk.safetensors`` (needs torch and timm; timm backbones only).

    ``combined=True`` reads it from ``model.safetensors`` instead.

    Takes the same uint8 square images as the ONNX trunk and returns ``features``: the resample to the
    model size (identity grid, bilinear, reflection padding, ``align_corners=True``, as mini_trainer's
    evaluation transform) and the normalisation are those of the graph.
    """
    import timm
    import torch
    import torch.nn.functional as F
    from safetensors.torch import load_file

    folder = Path(folder)
    config = json.loads((folder / "config.json").read_text())
    backbone, prep = config["trunk"]["backbone"], config["preprocessing"]
    if not backbone.startswith("timm:"):
        raise ValueError(f"torch_trunk rebuilds timm backbones only, not {backbone}")
    if prep["read_size"] > 2 * prep["model_size"]:  # mini_trainer then area-downsamples first; not reproduced here
        raise ValueError("torch_trunk supports read sizes up to twice the model size")
    model = timm.create_model(backbone.removeprefix("timm:"), pretrained=False, num_classes=0)
    if combined:
        from safetensors import safe_open

        with safe_open(str(folder / "model.safetensors"), framework="pt") as handle:
            state = {k.removeprefix("trunk."): handle.get_tensor(k) for k in handle.keys() if k.startswith("trunk.")}
    else:
        state = load_file(str(folder / config["trunk"]["safetensors"]))
    model.load_state_dict(state, strict=True)
    mean = torch.tensor(prep["mean"]).view(1, 3, 1, 1)
    std = torch.tensor(prep["std"]).view(1, 3, 1, 1)

    class Trunk(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = model.eval()

        def forward(self, images):
            x = images.float().div(255)
            size = prep["model_size"]
            if x.shape[-1] != size:
                theta = torch.eye(2, 3).expand(len(x), 2, 3)
                grid = F.affine_grid(theta, [len(x), 3, size, size], align_corners=True)
                x = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=True)
            return self.backbone((x - mean) / std)

    return Trunk().eval()


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}


def image_paths(arguments) -> list[str]:
    """Image paths as given; a folder becomes its images (searched recursively, sorted)."""
    paths = []
    for argument in arguments:
        if Path(argument).is_dir():
            paths += sorted(str(p) for p in Path(argument).rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES and p.is_file())
        else:
            paths.append(argument)
    return paths


def read_taxa(path: str | Path) -> list[str]:
    """One taxon per line; blank lines and lines starting with # are skipped."""
    lines = (line.strip() for line in Path(path).read_text().splitlines())
    return [line for line in lines if line and not line.startswith("#")]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("images", nargs="+", help="image files or folders (searched recursively)")
    # absolute(), not resolve(): in a Hugging Face cache snapshot this file links into blobs/, away from config.json
    parser.add_argument("--release", default=str(Path(__file__).absolute().parent), help="release folder (default: this file's)")
    parser.add_argument("--head", default=None, help="head name in config.json (default: its default_head)")
    parser.add_argument("--trunk", default=None, help="trunk graph, e.g. trunk_fp16.onnx (default: config)")
    parser.add_argument("--top", type=int, default=1)
    parser.add_argument(
        "--taxa", default=None, help="text file, one taxon per line (any rank): answer only among them (groupings are not restricted)"
    )
    parser.add_argument(
        "--backoff",
        action="store_true",
        help="also report the finest rank whose top taxon reaches its back-off threshold (needs the head's thresholds; not with --taxa)",
    )
    parser.add_argument("--batch", type=int, default=32, help="images per trunk pass (default: 32)")
    parser.add_argument("--threads", type=int, default=None, help="CPU threads for onnxruntime (default: its own, usually all cores)")
    parser.add_argument("--csv", default=None, help="write top-1 label and probability per rank (and grouping), one row per image")
    framings = "; ".join(f"'{name}': {text}" for name, text in FRAMINGS.items()).replace("%", "%%")
    parser.add_argument(
        "--framing",
        choices=list(FRAMINGS),
        default=None,
        help=f"how each image is made square before reading. {framings}. Default: the release's (config.json)",
    )
    args = parser.parse_args()
    release = Release(args.release, head=args.head, trunk=args.trunk, threads=args.threads, framing=args.framing)
    head = release.head
    if args.backoff and args.taxa:
        parser.error("--backoff thresholds were set on the whole head; they do not apply to the probabilities of a --taxa list")
    if args.backoff and release.backoff is None:
        parser.error("this head has no back-off thresholds")
    if args.taxa:
        head, missing = restrict(head, read_taxa(args.taxa))
        if missing:
            print(f"{len(missing)} taxa not in the model (left out):", *missing, sep="\n  ", file=sys.stderr)
    paths = image_paths(args.images)
    with open(args.csv, "w", newline="") if args.csv else contextlib.nullcontext() as handle:
        writer = csv.writer(handle) if handle else None
        if writer:
            names = list(head.ranks) + list(release.groupings)
            backoff_columns = ["backoff_rank", "backoff_taxon", "backoff_probability"] if args.backoff else []
            writer.writerow(["path"] + [column for name in names for column in (name, f"{name}_probability")] + backoff_columns)
        for start in range(0, len(paths), args.batch):
            batch = paths[start : start + args.batch]
            for path, result in zip(batch, release.predict(batch, top=args.top, head=head, backoff=args.backoff)):
                answer = result.pop("backoff", None)
                if writer:
                    row = [path] + [v for name in names for v in (result[name][0][0], f"{result[name][0][1]:.6f}")]
                    if answer:
                        row += [answer[0] or "none", answer[1], f"{answer[2]:.6f}"]
                    writer.writerow(row)
                    continue
                print(path)
                for rank, candidates in result.items():
                    print(f"  {rank:10s} " + ", ".join(f"{label} {p:.3f}" for label, p in candidates))
                if answer:
                    rank, label, p = answer
                    print(
                        f"  {'backoff':10s} "
                        + (f"{rank}: {label} {p:.3f}" if rank else f"none confident (top {head.ranks[-1]}: {label} {p:.3f})")
                    )
    if args.csv:
        print(f"{len(paths)} images -> {args.csv}")


if __name__ == "__main__":
    main()
