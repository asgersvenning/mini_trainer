"""mt_release on a tiny timm ConvNeXt: export, real-image verification, head scoring, subsets, packaging."""

import ast
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from mini_trainer.hierarchical.model import HierarchicalClassifier
from mini_trainer.release import add_head, export_release, package_hf, standalone, verify_release
from mini_trainer.release.build import load_checkpoint, split, write_head

pytestmark = pytest.mark.skipif(
    any(importlib.util.find_spec(name) is None for name in ("onnx", "onnxscript", "onnxruntime", "safetensors", "timm")),
    reason="Install mt-trainer[export,timm] and safetensors to run release tests",
)

SPECIES = {f"s{i}": i for i in range(6)}
TREE = [torch.tensor([0, 0, 1, 1, 2, 2]), torch.tensor([0, 0, 1])]
CLS2IDX = {"0": SPECIES, "1": {"g0": 0, "g1": 1, "g2": 2}, "2": {"f0": 0, "f1": 1}}


def build(magnitude_after_angle=False, seed=0):
    torch.manual_seed(seed)
    model, _ = HierarchicalClassifier.build(
        model_type="timm:convnext_atto.d2_in1k",  # tagged, like ToL's convnext_large.dinov3_lvd1689m
        model_args={"pretrained": False},
        num_classes=6,
        sparse_masks=TREE,
        cls2idx=CLS2IDX,
        hidden=True,
        normalized=True,
        trainable_scale=True,
        trainable_bias=True,
        magnitude_after_angle=magnitude_after_angle,
        resize_method="crop",
        read_size=40,
        resize_size=32,
    )
    head = model.head.fc
    with torch.no_grad():  # learned-looking magnitudes and biases, so the formula is exercised
        head.linear.parametrizations.weight.original0.uniform_(0.5, 2.0)
        head.linear.bias.normal_()
    return model.eval()


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    root = tmp_path_factory.mktemp("release")
    weights = root / "tiny.pt"
    torch.save(build().state_dict(), weights)
    rng = np.random.default_rng(0)
    images = []
    for i, (w, h) in enumerate([(64, 48), (37, 90), (120, 120), (25, 30), (80, 41), (300, 200)]):
        path = root / f"img{i}.png"
        Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8)).save(path)
        images.append(str(path))
    return weights, images


@pytest.fixture(scope="module")
def release(checkpoint, tmp_path_factory):
    weights, _ = checkpoint
    return export_release(weights, tmp_path_factory.mktemp("out") / "release", ranks=["species", "genus", "family"], head_name="tiny")


def test_release_reproduces_mini_trainer(checkpoint, release):
    weights, images = checkpoint
    report = verify_release(release, weights, images, timing=False)
    assert report["preprocessing"]["identical_images"] == 1.0
    assert report["pass"], json.dumps(report["artifacts"], indent=1)
    for name in ("trunk.onnx", "model.onnx", "trunk.safetensors"):
        art = report["artifacts"][name]
        assert all(rank["top1_agreement"] == 1.0 for rank in art["ranks"].values()), name
        assert all(rank["max_abs_logit_diff"] < 1e-3 for rank in art["ranks"].values()), name
    assert report["artifacts"]["model.safetensors"]["pass"]  # combined file: same tensors as the separate ones
    config = json.loads((release / "config.json").read_text())
    assert config["heads"]["tiny"]["sizes"] == [6, 3, 2]
    assert json.loads((release / "heads/tiny.json").read_text())["labels"][1] == ["g0", "g1", "g2"]


@pytest.mark.parametrize("magnitude_after_angle", [False, True])
def test_score_matches_the_classifier(tmp_path, magnitude_after_angle):
    model = build(magnitude_after_angle)
    trunk, classifier = split(model)
    write_head(tmp_path, "h", classifier, ["species", "genus", "family"], "test")
    head = standalone.load_head(tmp_path / "heads/h.safetensors", tmp_path / "heads/h.json")
    features = torch.randn(5, classifier.in_features)
    with torch.no_grad():
        expected = classifier(features)
    _, ranks = standalone.score(features.numpy(), head)
    for got, want in zip(ranks, expected, strict=True):
        np.testing.assert_allclose(got, want.numpy(), rtol=1e-5, atol=1e-4)


def test_species_list_is_a_subset_of_rows(tmp_path):
    model = build()
    _, classifier = split(model)
    write_head(tmp_path, "h", classifier, ["species", "genus", "family"], "test")
    head = standalone.load_head(tmp_path / "heads/h.safetensors", tmp_path / "heads/h.json")
    rows = [0, 1, 4]
    features = torch.randn(4, classifier.in_features)
    classifier.set_active_features(rows)
    with torch.no_grad():
        expected = classifier(features)
    mapping = classifier._preprocess_metadata()["cls2idx"]
    local = standalone.subset(head, rows)
    _, ranks = standalone.score(features.numpy(), local)
    for k, (got, want) in enumerate(zip(ranks, expected, strict=True)):
        order = [mapping[str(k)][label] for label in local.labels[k]]  # compare class by class, by name
        np.testing.assert_allclose(got, want.numpy()[:, order], rtol=1e-5, atol=1e-4)
    assert local.labels == [["s0", "s1", "s4"], ["g0", "g2"], ["f0", "f1"]]


def test_add_head_requires_the_same_trunk(checkpoint, release, tmp_path):
    weights, _ = checkpoint
    add_head(weights, release, "copy")
    assert "copy" in json.loads((release / "config.json").read_text())["heads"]
    other = tmp_path / "other.pt"
    torch.save(build(seed=1).state_dict(), other)
    with pytest.raises(ValueError, match="different trunk"):
        add_head(other, release, "other")


def test_package_hf_is_ready_only_with_a_licence(checkpoint, release):
    weights, images = checkpoint
    verify_release(release, weights, images, timing=False)
    card = {"title": "Tiny", "summary": "A test release."}
    assert package_hf(release, "user/tiny", card, example_image=str(images[0])) == ["card field missing: license"]
    assert package_hf(release, "user/tiny", {**card, "license": "mit"}, example_image=str(images[0])) == []
    assert (release / "predict.py").read_text() == Path(standalone.__file__).read_text()
    assert "## Verification" in (release / "README.md").read_text()


def test_package_hf_strips_traces_and_rejects_forbidden_words(checkpoint, release, tmp_path):
    import shutil

    import onnx

    from mini_trainer.release.card import searchable

    weights, images = checkpoint
    folder = shutil.copytree(release, tmp_path / "release")
    proto = onnx.load(str(folder / "trunk.onnx"))  # as torch's exporter writes them, in a release exported before
    proto.graph.node[0].metadata_props.add(key="pkg.torch.onnx.stack_trace", value='File "/home/someone/project/x.py"')
    onnx.save(proto, str(folder / "trunk.onnx"))
    verify_release(folder, weights, images, timing=False)
    card = {"title": "Tiny", "summary": "From the hush project.", "license": "mit", "forbid": ["hush"]}
    problems = package_hf(folder, "user/tiny", card, example_image=str(images[0]))
    assert len(problems) == 1 and problems[0].startswith("README.md contains 'hush' x1")
    assert b"stack_trace" not in searchable(folder / "trunk.onnx")
    assert package_hf(folder, "user/tiny", {**card, "summary": "A test release."}, example_image=str(images[0])) == []


def test_standalone_does_not_import_mini_trainer():
    tree = ast.parse(Path(standalone.__file__).read_text())
    modules = {alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
    modules |= {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module}
    assert not any(isinstance(node, ast.ImportFrom) and node.level for node in ast.walk(tree))
    assert not {m for m in modules if m.split(".")[0] == "mini_trainer"}


def test_load_checkpoint_round_trip(checkpoint):
    weights, _ = checkpoint
    model, preprocess = load_checkpoint(weights)
    assert preprocess.transform.read_size == 40 and preprocess.transform.size == 32


def test_combined_file_check_detects_one_changed_byte(release, tmp_path):
    import shutil

    from mini_trainer.release.verify import same_tensors

    folder = tmp_path / "copy"
    shutil.copytree(release, folder)
    parts = {"trunk.": "trunk.safetensors", "head.": json.loads((folder / "config.json").read_text())["heads"]["tiny"]["file"]}
    assert same_tensors(folder, "model.safetensors", parts)
    data = bytearray((folder / "model.safetensors").read_bytes())
    data[-1] ^= 1  # the last byte belongs to the last tensor's data
    (folder / "model.safetensors").write_bytes(bytes(data))
    assert not same_tensors(folder, "model.safetensors", parts)


def lineage_head():
    """Four species in three genera, two families, two kingdoms; labels are lineages, as in ToL heads."""
    species = [
        "Animalia|Noctuidae|Agrotis|Agrotis_segetum",
        "Animalia|Noctuidae|Agrotis|Agrotis_ipsilon",
        "Animalia|Noctuidae|Noctua|Noctua_pronuba",
        "Plantae|Rosaceae|Rosa|Rosa_canina",
    ]
    labels = [
        species,
        ["Animalia|Noctuidae|Agrotis", "Animalia|Noctuidae|Noctua", "Plantae|Rosaceae|Rosa"],
        ["Animalia|Noctuidae", "Plantae|Rosaceae"],
        ["Animalia", "Plantae"],
    ]
    rng = np.random.default_rng(0)
    direction = rng.normal(size=(4, 8)).astype(np.float32)
    return standalone.Head(
        direction=direction / np.linalg.norm(direction, axis=1, keepdims=True),
        magnitude=np.ones(4, np.float32),
        bias=np.zeros(4, np.float32),
        parents=[np.array([0, 0, 1, 2]), np.array([0, 0, 1]), np.array([0, 1])],
        ranks=["species", "genus", "family", "kingdom"],
        labels=labels,
    )


def test_restrict_matches_names_at_any_rank():
    head = lineage_head()
    local, missing = standalone.restrict(head, ["agrotis segetum", "NOCTUA", "Plantae|Rosaceae", "Nope"])
    assert local.labels[0] == [head.labels[0][i] for i in (0, 2, 3)]
    assert missing == ["Nope"]
    local, missing = standalone.restrict(head, [" Noctuidae "])
    assert len(local.labels[0]) == 3 and local.labels[3] == ["Animalia"] and missing == []
    with pytest.raises(ValueError, match="none of the taxa"):
        standalone.restrict(head, ["Animalia|Noct"])  # a lineage prefix matches whole names only


def test_predict_cli_reads_folders_in_batches_with_taxa_and_csv(checkpoint, release, tmp_path, monkeypatch, capsys):
    import csv
    import shutil
    import sys

    _, images = checkpoint
    folder = tmp_path / "photos"
    (folder / "sub").mkdir(parents=True)
    shutil.copy(images[0], folder / "b.png")
    shutil.copy(images[1], folder / "sub" / "a.PNG")
    Image.open(images[2]).convert("RGB").save(folder / "c.jpg")
    (folder / "notes.txt").write_text("not an image")
    taxa = tmp_path / "taxa.txt"
    taxa.write_text("# my list\n\ng1\nnope\n")
    sizes = []
    embed = standalone.Release.embed
    monkeypatch.setattr(standalone.Release, "embed", lambda self, paths: sizes.append(len(paths)) or embed(self, paths))
    out = tmp_path / "predictions.csv"
    argv = ["predict.py", str(folder), "--release", str(release), "--batch", "2", "--taxa", str(taxa), "--csv", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    standalone.main()
    assert sizes == [2, 1]
    assert "nope" in capsys.readouterr().err
    rows = list(csv.reader(out.open()))
    assert rows[0] == ["path", "species", "species_probability", "genus", "genus_probability", "family", "family_probability"]
    assert [row[0] for row in rows[1:]] == [str(folder / "b.png"), str(folder / "c.jpg"), str(folder / "sub" / "a.PNG")]
    for row in rows[1:]:
        assert row[1] in ("s2", "s3") and row[3] == "g1" and row[4] == "1.000000" and 0.5 <= float(row[2]) <= 1


def test_card_sections_file_and_single_file_sentence(release, tmp_path):
    from mini_trainer.release.card import model_card

    config = json.loads((release / "config.json").read_text())
    guide = tmp_path / "guide.md"
    guide.write_text("## Getting the files\n\nThe owner's own guide.\n")
    text = model_card(config, {}, {"sections_file": str(guide)})
    assert "## Quick start" not in text
    assert text.index("## Getting the files") < text.index("## How the model is split")
    assert "For a single file, `model.safetensors`" in text  # the tiny release has the combined files
    split_only = {**config, "files": {k: v for k, v in config["files"].items() if not k.startswith("model.")}}
    text = model_card(split_only, {}, {})
    assert "## Quick start" in text and "model.safetensors" not in text


def test_framing_pads_with_the_border_colour():
    rng = np.random.default_rng(1)
    pixels = rng.integers(0, 256, (10, 21, 3), dtype=np.uint8)
    image = Image.fromarray(pixels)
    ring = np.ones((10, 21), bool)
    ring[2:-2, 2:-2] = False
    fill = np.round(pixels[ring].mean(0)).astype(np.uint8)
    assert standalone.frame(image, "crop") is image
    margin = np.asarray(standalone.frame(image, "margin"))
    assert margin.shape == (10 + 2 * 3, 21 + 2 * 6, 3)  # ceil(0.25 * 10) rows, ceil(0.25 * 21) columns on each side
    np.testing.assert_array_equal(margin[3:13, 6:27], pixels)
    assert (margin[:3] == fill).all() and (margin[:, :6] == fill).all() and (margin[-3:] == fill).all()
    square = np.asarray(standalone.frame(image, "square"))
    assert square.shape == (21, 21, 3)
    np.testing.assert_array_equal(square[5:15], pixels)  # 11 rows: 5 above, 6 below
    assert (square[:5] == fill).all() and (square[15:] == fill).all()
    tall = np.asarray(standalone.frame(Image.fromarray(pixels.transpose(1, 0, 2).copy()), "square"))
    np.testing.assert_array_equal(tall[:, 5:15], pixels.transpose(1, 0, 2))
    with pytest.raises(ValueError, match="framing must be one of"):
        standalone.frame(image, "pad")


def test_export_records_the_framing_and_predict_uses_it(checkpoint, tmp_path):
    weights, images = checkpoint
    with pytest.raises(ValueError, match="framing must be one of"):
        export_release(weights, tmp_path / "bad", framing="pad")
    folder = export_release(weights, tmp_path / "margin", fp16=False, combined=False, framing="margin")
    assert json.loads((folder / "config.json").read_text())["preprocessing"]["framing"] == "margin"
    release = standalone.Release(folder)
    assert release.framing == "margin"
    np.testing.assert_array_equal(release.pixels(images[:1])[0], standalone.read_square(images[0], 40, "margin"))
    assert standalone.Release(folder, framing="crop").framing == "crop"
    report = verify_release(folder, weights, images, timing=False)  # verification reads with crop: mini_trainer's own read
    assert report["pass"] and report["preprocessing"]["identical_images"] == 1.0


def test_grouping_sums_class_probabilities(checkpoint, release, tmp_path, monkeypatch):
    import csv
    import shutil
    import sys

    from mini_trainer.release import add_grouping

    _, images = checkpoint
    folder = shutil.copytree(release, tmp_path / "release")
    labels = [f"s{i}" for i in range(6)]
    with pytest.raises(ValueError, match="6 finest classes"):
        add_grouping(folder, "groups", ["A", "B"], [0, 1], head="tiny")
    with pytest.raises(ValueError, match="not head 'tiny'"):
        add_grouping(folder, "groups", ["A", "B"], [0] * 6, head="tiny", labels=labels[::-1])
    add_grouping(folder, "groups", ["A", "B"], [0, 0, 1, 1, 1, 0], head="tiny", labels=labels)
    with pytest.raises(FileExistsError):
        add_grouping(folder, "groups", ["A", "B"], [0] * 6, head="tiny")
    model = standalone.Release(folder, head="tiny")
    full = model.predict(images[:2], top=6)
    for result in full:
        species = dict(result["species"])
        groups = dict(result["groups"])
        assert groups["A"] == pytest.approx(species["s0"] + species["s1"] + species["s5"], abs=1e-6)
        assert groups["A"] + groups["B"] == pytest.approx(1, abs=1e-6)
    out = tmp_path / "p.csv"
    monkeypatch.setattr(sys, "argv", ["predict.py", images[0], "--release", str(folder), "--head", "tiny", "--csv", str(out)])
    standalone.main()
    rows = list(csv.reader(out.open()))
    assert rows[0][-2:] == ["groups", "groups_probability"] and rows[1][-2] in ("A", "B")
    local, _ = standalone.restrict(model.head, ["s2", "s3"])  # groupings read the unrestricted head
    restricted = model.predict(images[:2], head=local, top=2)
    for a, b in zip(restricted, model.predict(images[:2], top=2)):
        assert a["groups"] == b["groups"] and [label for label, _ in a["species"]] in (["s2", "s3"], ["s3", "s2"])
    from mini_trainer.release.card import model_card

    config = json.loads((folder / "config.json").read_text())
    text = model_card(config, {}, {}, folder)
    assert "`heads/tiny.groups.json`" in text and "- `groups` (head `tiny`): 2 categories" in text and "- `margin`:" in text


def test_linear_grouping_is_gated_by_the_summed_category(checkpoint, release, tmp_path, monkeypatch):
    import shutil

    from mini_trainer.release import add_grouping

    _, images = checkpoint
    folder = shutil.copytree(release, tmp_path / "release")
    rng = np.random.default_rng(0)
    linear = {"mu": rng.normal(size=6), "sd": rng.uniform(0.5, 2, 6), "W": rng.normal(size=(6, 2)), "b": rng.normal(size=2)}
    linear |= {"categories": np.array(["A", "B"]), "C": np.float64(0.1), "view": np.array("v")}
    index = [0, 0, 1, 1, 2, 2]
    with pytest.raises(ValueError, match="gate category"):
        add_grouping(folder, "g", ["A", "B", "Other"], index, head="tiny", linear=linear, gate="Nope")
    with pytest.raises(ValueError, match="without 'A'"):
        add_grouping(folder, "g", ["A", "B", "Other"], index, head="tiny", linear=linear, gate="A")
    add_grouping(folder, "g", ["A", "B", "Other"], index, head="tiny", linear=linear, gate="Other")
    data = json.loads((folder / "heads/tiny.g.json").read_text())
    assert data["linear"]["file"] == "heads/tiny.g.safetensors" and data["linear"]["source"] == {"C": 0.1, "view": "v"}
    model = standalone.Release(folder, head="tiny")
    features, _ = model.embed(images)
    logits = standalone.score(features, model.head)[1][0].astype(np.float64)
    p = standalone.softmax(logits)
    gate = p[:, 4:].sum(1, keepdims=True)
    z = ((logits - linear["mu"]) / linear["sd"]) @ linear["W"] + linear["b"]
    expected = np.concatenate([standalone.softmax(z) * (1 - gate), gate], 1)
    for got, want in zip(model.predict(images, top=3), expected):
        np.testing.assert_allclose([dict(got["g"])[c] for c in ("A", "B", "Other")], want, rtol=1e-4, atol=1e-6)
    with pytest.raises(ValueError, match="split_by_map needs two or more"):
        add_grouping(folder, "s", ["A", "B", "Other"], index, head="tiny", linear=linear, gate="Other", split_by_map=["A", "Other"])
    add_grouping(folder, "s", ["A", "B", "Other"], index, head="tiny", linear=linear, gate="Other", split_by_map=["A", "B"])
    summed = np.concatenate([p[:, :2].sum(1, keepdims=True), p[:, 2:4].sum(1, keepdims=True), gate], 1)
    split = expected.copy()
    split[:, :2] = expected[:, :2].sum(1, keepdims=True) * summed[:, :2] / summed[:, :2].sum(1, keepdims=True)
    model = standalone.Release(folder, head="tiny")
    for got, want in zip(model.predict(images, top=3), split):
        np.testing.assert_allclose([dict(got["s"])[c] for c in ("A", "B", "Other")], want, rtol=1e-4, atol=1e-6)
    from mini_trainer.release.card import model_card

    text = model_card(json.loads((folder / "config.json").read_text()), {}, {}, folder)
    assert "`heads/tiny.s.json`, `heads/tiny.s.safetensors`" in text  # the weights are listed with their map
    add_grouping(folder, "g", ["A", "B", "Other"], index, head="tiny", replace=True)  # back to the summed map
    assert not (folder / "heads/tiny.g.safetensors").exists() and "linear" not in json.loads((folder / "heads/tiny.g.json").read_text())


def test_card_lists_present_files_framing_tags_and_extra_checks(checkpoint, tmp_path):
    from mini_trainer.release.card import model_card

    weights, images = checkpoint
    folder = export_release(weights, tmp_path / "r", fp16=False, combined=False, framing="margin")
    verify_release(folder, weights, images, timing=False)
    check = {
        "description": "all crops",
        "images": 1234,
        "framing": "margin",
        "top1_agreement": 0.9995,
        "max_abs_diff": 0.075,
        "note": "acc 0.9",
    }
    verification = json.loads((folder / "verification.json").read_text())
    assert all("/" not in p for p in verification["example_images"])  # names only
    verification["example_images"] = [str(images[0])]  # as older verify runs wrote them
    (folder / "verification.json").write_text(json.dumps(verification))
    svg = tmp_path / "pipe.svg"
    svg.write_text('<svg xmlns="http://www.w3.org/2000/svg"/>')
    extra = {"pipeline_image": str(svg), "pipeline_diagram": "image\n  |\n  v\ntrunk"}
    extra |= {"references": "- A. B. (2025), *Paper*.", "citation": "@misc{x}"}
    card = {"title": "T", "summary": "S", "license": "mit", "tags": ["onnx", "bio"], **extra}
    assert package_hf(folder, "user/tiny", card, example_image=str(images[0]), checks=[check]) == []
    assert json.loads((folder / "verification.json").read_text())["example_images"] == [Path(images[0]).name]
    text = (folder / "README.md").read_text()
    assert str(Path(images[0]).parent) not in text
    split = text.index("## How the model is split")
    assert text.index("![Prediction pipelines](pipe.svg)", split) < text.index("```text\nimage", split) < text.index("The **trunk**", split)
    assert (folder / "pipe.svg").read_text() == svg.read_text()
    assert "pipe.svg" in json.loads((folder / "config.json").read_text())["files"]
    assert text.index("## References\n\n- A. B. (2025), *Paper*.") < text.index("## Citation")
    assert "trunk_fp16.onnx" not in text and "The **trunk** (`trunk.onnx`, `trunk.safetensors`)" in text
    assert text.count("  - onnx") == 1 and text.index("  - onnx") < text.index("  - bio") < text.index("  - safetensors")
    assert "framed `margin`" in text
    assert "| all crops | 1,234 | `margin` | 99.950% | 0.075 (logits) | acc 0.9 |" in text
    (folder / "__pycache__").mkdir()
    (folder / "__pycache__/predict.cpython-314.pyc").write_bytes(b"x")
    card = {"title": "T", "summary": "S", "license": "mit"}
    problems = package_hf(folder, "user/tiny", card, example_image=str(images[0]), checks=[{**check, "images": 5}])
    assert len(problems) == 1 and "bytecode cache" in problems[0]
    assert [c["images"] for c in json.loads((folder / "verification.json").read_text())["extra_checks"]] == [5]
    config = json.loads((folder / "config.json").read_text())
    assert "| all crops | 5 |" in model_card(config, json.loads((folder / "verification.json").read_text()), {}, folder)


def test_back_off_answers_at_the_first_confident_rank():
    backoff = standalone.Backoff([np.array([0.9, np.inf]), np.array([0.6, 0.6]), np.array([np.inf])])
    top = [np.array([0, 1, 0, 1]), np.array([0, 1, 1, 0]), np.array([0, 0, 0, 0])]
    p = [np.array([0.95, 0.99, 0.5, 0.5]), np.array([0.97, 0.7, 0.55, 0.59]), np.array([1.0, 1.0, 0.8, 0.9])]
    rank, taxon, prob = standalone.back_off(top, p, backoff)
    assert rank.tolist() == [0, 1, -1, -1]  # inf: never at that taxon; no rank confident: -1 and the coarsest top
    assert taxon.tolist() == [0, 1, 0, 0] and prob.tolist() == [0.95, 0.7, 0.8, 0.9]


def test_backoff_thresholds_in_a_release(checkpoint, release, tmp_path, monkeypatch):
    import csv
    import shutil
    import sys

    from mini_trainer.release import add_backoff
    from mini_trainer.release.card import model_card

    _, images = checkpoint
    folder = shutil.copytree(release, tmp_path / "release")
    with pytest.raises(ValueError, match="One threshold per taxon"):
        add_backoff(folder, [np.zeros(6), np.zeros(2), np.zeros(2)], head="tiny")
    never = [np.full(6, np.inf), np.full(3, np.inf), np.full(2, np.inf)]
    add_backoff(folder, never, head="tiny", info={"target": 0.95})
    with pytest.raises(FileExistsError):
        add_backoff(folder, never, head="tiny")
    model = standalone.Release(folder, head="tiny")
    assert model.backoff.info["target"] == 0.95
    plain = model.predict(images[:3])
    for got, want in zip(model.predict(images[:3], backoff=True), plain):
        assert got["backoff"] == (None, *want["family"][0])  # no rank confident: the top family
    add_backoff(folder, [np.full(6, np.inf), np.zeros(3), np.zeros(2)], head="tiny", replace=True)
    model = standalone.Release(folder, head="tiny")
    for got, want in zip(model.predict(images[:3], backoff=True), plain):
        assert got["backoff"][0] == "genus" and got["backoff"][1:] == pytest.approx(want["genus"][0], abs=1e-6)
    local, _ = standalone.restrict(model.head, ["g1"])
    with pytest.raises(ValueError, match="restricted head"):
        model.predict(images[:1], head=local, backoff=True)
    out = tmp_path / "p.csv"
    monkeypatch.setattr(sys, "argv", ["predict.py", images[0], "--release", str(folder), "--head", "tiny", "--backoff", "--csv", str(out)])
    standalone.main()
    rows = list(csv.reader(out.open()))
    assert rows[0][-3:] == ["backoff_rank", "backoff_taxon", "backoff_probability"] and rows[1][-3] == "genus"
    taxa = tmp_path / "taxa.txt"
    taxa.write_text("g1\n")
    monkeypatch.setattr(
        sys, "argv", ["predict.py", images[0], "--release", str(folder), "--head", "tiny", "--backoff", "--taxa", str(taxa)]
    )
    with pytest.raises(SystemExit):
        standalone.main()
    text = model_card(json.loads((folder / "config.json").read_text()), {}, {"backoff": "Numbers."}, folder)
    assert "`heads/tiny.backoff.safetensors`" in text and "## Back-off (`predict.py --backoff`)" in text and "Numbers." in text
