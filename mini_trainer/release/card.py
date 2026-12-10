"""Turn a verified release folder into a Hugging Face model repository, locally. Nothing is uploaded.

The card is generated from the release itself (files, sizes, preprocessing, heads, verification) and
from a small JSON file the model's owner writes: title, summary, licence, training, results with their
sources, limitations, references, citation, an optional diagram of the prediction pipeline, a note on a head's back-off
thresholds (``backoff``), and words no packaged file may contain (``forbid``, e.g. a project's name; ``/home/``
and the home folder are always forbidden). The licence is never guessed: without one the folder is reported as not
ready. :func:`package_hf` ends with the one command that would upload the folder.
"""

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

from .build import strip_onnx_file, write_config
from .standalone import FRAMINGS

REQUIRED = ("title", "summary", "license")


def grouping_files(folder, h: dict) -> list[str]:
    """A head's grouping files: each map, then its linear head's weights when it has one."""
    files = []
    for file in h.get("groupings", {}).values():
        files.append(file)
        if folder and (linear := json.loads((Path(folder) / file).read_text()).get("linear")):
            files.append(linear["file"])
    return files


def grouping_line(name: str, head: str, data: dict) -> str:
    """One card line for a grouping file (summed map, or a linear head gated by one category's summed probability)."""
    text = f"- `{name}` (head `{head}`): {len(data['categories'])} categories; "
    if "linear" not in data:
        return text + "each category's probability is the sum of its classes' probabilities (`predict.py` reports it after the ranks)."
    gate = data["linear"]["gate"]
    return text + (
        f"`{gate}` is the sum of its classes' probabilities; the others are a linear head on the finest logits "
        f"(`{data['linear']['file']}`: `softmax(((logits - mu) / sd) @ weight + bias)`) times `1 - P({gate})`"
        + (
            f"; the total of {', '.join(f'`{c}`' for c in data['linear']['split_by_map'])} is shared among them in the "
            "proportions of their summed probabilities"
            if data["linear"].get("split_by_map")
            else ""
        )
        + ". `predict.py` reports it after the ranks, from the unrestricted head."
    )


def model_card(config: dict, verification: dict, card: dict, folder: str | Path | None = None) -> str:
    prep, trunk = config["preprocessing"], config["trunk"]
    heads = config["heads"]
    default = heads[config["default_head"]]
    sizes = {path: entry["size"] / 1e6 for path, entry in config["files"].items()}
    front = ["---", f"license: {card.get('license', 'TODO-OWNER-DECISION')}"]
    front += [f"{key}: {card[key]}" for key in ("license_name", "license_link", "base_model") if key in card]
    front += ["library_name: onnx", "pipeline_tag: image-classification", "tags:"]
    tags = list(dict.fromkeys([*card.get("tags", []), "onnx", "safetensors", "mini_trainer"]))  # card's first, no repeats
    front += [f"  - {tag}" for tag in tags] + ["---", ""]
    head_rows = [
        f"| `{name}` | {', '.join(f'{rank} ({n:,})' for rank, n in zip(h['ranks'], h['sizes']))} | "
        + ", ".join(f"`{f}`" for f in (h["file"], h["labels"], *grouping_files(folder, h), *([h["backoff"]] if "backoff" in h else [])))
        + " |"
        for name, h in heads.items()
    ]
    grouping_lines = (
        [
            grouping_line(name, head, json.loads((Path(folder) / file).read_text()))
            for head, h in heads.items()
            for name, file in h.get("groupings", {}).items()
        ]
        if folder
        else []
    )
    framing = prep.get("framing", "crop")
    trunk_files = ", ".join(f"`{f}`" for f in ("trunk.onnx", "trunk_fp16.onnx", "trunk.safetensors") if f in config["files"])
    extra = [
        f"| {c['description']} | {c['images']:,} | `{c['framing']}` | {c['top1_agreement']:.3%} | "
        f"{c['max_abs_diff']:.2g} ({c.get('quantity', 'logits')}) | {c.get('note', '')} |"
        for c in verification.get("extra_checks", [])
    ]
    file_rows = [f"| `{path}` | {f'{mb:,.1f} MB' if mb >= 0.1 else f'{mb * 1e3:,.1f} kB'} |" for path, mb in sizes.items()]
    checks = []
    for name, art in verification.get("artifacts", {}).items():
        if "ranks" in art:
            worst = min(r["top1_agreement"] for r in art["ranks"].values())
            dmax = max(r["max_abs_logit_diff"] for r in art["ranks"].values())
            checks.append(f"| `{name}` | {worst:.2%} | {dmax:.1e} | {art['embedding_cosine_min']:.5f} |")
    results = [f"- {r['claim']}" + (f" (source: {r['source']})" if r.get("source") else "") for r in card.get("results", [])]
    quick_start = [
        "## Quick start",
        "",
        "```bash",
        "pip install onnxruntime numpy pillow safetensors",
        "python predict.py photo.jpg --top 3",
        "```",
        "",
        "```python",
        "from predict import Release, subset",
        "release = Release('.')                               # trunk.onnx + the default head",
        "print(release.predict(['photo.jpg'], top=3))         # per rank: [(label, probability), ...]",
        "features, embedding = release.embed(['photo.jpg'])   # embedding: unit length, cosine = dot product",
        "local = subset(release.head, rows=[0, 5, 9])         # a species list is a subset of rows",
        "print(release.predict(['photo.jpg'], head=local))",
        "```",
    ]
    if "sections_file" in card:  # the owner's own guide replaces the quick start
        quick_start = [Path(card["sections_file"]).read_text().strip()]
    backoff = []
    for name, h in heads.items():
        if "backoff" in h:
            backoff += [
                "## Back-off (`predict.py --backoff`)",
                "",
                f"`{h['backoff']}` holds the `{name}` head's back-off thresholds, stored per taxon at each rank. With",
                f"`--backoff`, `predict.py` also answers at the first rank, {h['ranks'][0]} first, whose top taxon's probability",
                f"reaches its threshold, or says that no rank does (and gives the top {h['ranks'][-1]}). In Python:",
                "`rank, taxon, p = back_off_logits(score(features, release.head)[1], release.backoff)` (rank -1: none).",
                "It is not defined for a taxon list (`--taxa`), whose renormalised probabilities the thresholds were not set on.",
                "",
                *([card["backoff"].strip(), ""] if card.get("backoff") else []),
            ]
    single = []
    if {"model.safetensors", "model.onnx"} <= set(config["files"]):
        single = [
            "For a single file, `model.safetensors` holds the trunk and the default head (`trunk.*`, `head.*`) and",
            "`model.onnx` is them as one graph (outputs `embedding` and `logits_<rank>`).",
        ]
    lines = front + [
        f"# {card.get('title', 'TODO: title')}",
        "",
        card.get("summary", "TODO: summary"),
        "",
        "| | |",
        "|---|---|",
        f"| **Trunk** | `{trunk['backbone']}`, {trunk['features']}-d features and the `{config['default_head']}` head's embedding |",
        f"| **Default head** | {', '.join(f'{rank} ({n:,})' for rank, n in zip(default['ranks'], default['sizes']))} |",
        f"| **Input** | one RGB image, framed `{framing}` ({FRAMINGS[framing]}), resized to {prep['read_size']} px; see Preprocessing |",
        f"| **Licence** | {card.get('license_text', card.get('license', '**not decided**'))} |",
        "",
        *quick_start,
        "",
        *backoff,
        "## How the model is split",
        "",
        *([f"![Prediction pipelines]({Path(card['pipeline_image']).name})", ""] if card.get("pipeline_image") else []),
        *((["```text", card["pipeline_diagram"].strip("\n"), "```", ""]) if card.get("pipeline_diagram") else []),
        f"The **trunk** ({trunk_files}) maps an image to `features`, the",
        "classifier's input, and to `embedding`, the default head's L2-normalised embedding (useful for retrieval and",
        "few-shot use on its own). A **head** (`heads/<name>.safetensors`) holds an optional hidden layer, one unit",
        "prototype per class with a learned magnitude `g` and bias `b`, and each class's parent at every rank.",
        "`predict.py` scores it with numpy:",
        "",
        "```",
        "logit_c = sqrt(D - 2) * asin(clamp(g_c * cos(embedding, prototype_c), -1 + 1e-7, 1 - 1e-7)) + b_c",
        "logit(parent) = logsumexp(logit(children))      # so softmax at any rank is that rank's marginal",
        "```",
        "",
        "Heads trained on the same frozen trunk share it; `config.json` records the trunk's hash, so a head can only",
        "be added to the trunk it was trained on.",
        *single,
        "safetensors is the format to fine-tune or load in PyTorch; ONNX is the format to deploy.",
        "",
        "| head | ranks (classes) | files |",
        "|---|---|---|",
        *head_rows,
        "",
        *((["Groupings (a head's finest classes to categories):", "", *grouping_lines, ""]) if grouping_lines else []),
        "## Preprocessing",
        "",
        f"Outside the graph: {prep['reader']} (`read_square` in `predict.py`). Inside the graph: {prep['in_graph']}",
        f"(model size {prep['model_size']} px). Feed `uint8` `[N, 3, {prep['read_size']}, {prep['read_size']}]`; do not normalise.",
        "",
        f"Framing, before the square read (`predict.py --framing`; this release's default is `{framing}`):",
        "",
        *[f"- `{name}`: {text}" for name, text in FRAMINGS.items()],
        "",
        "## Verification",
        "",
        f"Every file was checked against mini_trainer's own evaluation of the checkpoint on {verification.get('images', 0)}",
        "real images, through `predict.py`'s own reader with the `crop` framing, mini_trainer's own read (identical pixels for "
        f"{verification.get('preprocessing', {}).get('identical_images', 0):.1%} of images). This is agreement with the",
        "training framework, not accuracy. The largest logit differences are for classes whose cosine sits at the clamp",
        "(asin is vertical at -1 and 1), far below the top class; they do not change rankings.",
        "",
        "| file | top-1 agreement, worst rank | max logit difference | min embedding cosine |",
        "|---|---|---|---|",
        *checks,
        "",
        *(
            [
                "Further checks of the shipped `predict.py` against the checkpoint's own predictions:",
                "",
                "| check | images | framing | top-1 agreement | max abs difference | result |",
                "|---|---|---|---|---|---|",
                *extra,
                "",
            ]
            if extra
            else []
        ),
        "## Files",
        "",
        "| file | size |",
        "|---|---|",
        *file_rows,
        "",
        "## Results",
        "",
        *(results or ["No evaluation results are claimed in this card yet."]),
        "",
        "## Training",
        "",
        card.get("training", "TODO: training data and recipe."),
        "",
        "## Limitations",
        "",
        *[f"- {item}" for item in card.get("limitations", ["TODO: limitations."])],
        "",
        "## Licence",
        "",
        card.get("license_section", "**Not decided.** The model's owner must set the licence before release."),
        "",
    ]
    if card.get("references"):
        lines += ["## References", "", card["references"].strip(), ""]
    if "citation" in card:
        lines += ["## Citation", "", "```bibtex", card["citation"].strip(), "```", ""]
    return "\n".join(lines)


def check_predict_runs(folder: Path, image: str) -> str | None:
    """Run ``predict.py`` in a fresh, isolated interpreter; it must not import torch or mini_trainer."""
    code = (
        "import runpy, sys; image, folder = sys.argv[1:]; sys.argv = ['predict.py', image, '--release', folder];"
        "runpy.run_path(folder + '/predict.py', run_name='__main__');"
        "bad = sorted(m for m in ('torch', 'mini_trainer', 'timm') if m in sys.modules);"
        "sys.exit('imported ' + ', '.join(bad) if bad else 0)"
    )
    done = subprocess.run([sys.executable, "-I", "-c", code, image, str(folder)], capture_output=True, text=True)
    return None if done.returncode == 0 else (done.stderr or done.stdout).strip()[-500:]


def searchable(path: Path) -> bytes:
    """The bytes of a packaged file that can hold text: all, but a safetensors file's header only, an ONNX graph
    without its tensor data, nothing of ``.onnx.data`` (weights could match a short word by chance)."""
    if path.name.endswith(".onnx.data"):
        return b""
    with path.open("rb") as handle:
        if path.suffix == ".safetensors":
            return handle.read(int.from_bytes(handle.read(8), "little"))
        if path.suffix != ".onnx":
            return handle.read()
    import onnx

    proto = onnx.load(str(path), load_external_data=False)
    graphs = [proto.graph]
    while graphs:
        graph = graphs.pop()
        tensors = list(graph.initializer)
        for node in graph.node:
            for attribute in node.attribute:
                tensors += [*([attribute.t] if attribute.HasField("t") else []), *attribute.tensors]
                graphs += [*([attribute.g] if attribute.HasField("g") else []), *attribute.graphs]
        for tensor in tensors:
            for field in ("raw_data", "float_data", "int32_data", "int64_data", "double_data", "uint64_data"):
                tensor.ClearField(field)
    return proto.SerializeToString()


def forbidden_text(folder: Path, paths, words) -> list[str]:
    """One problem per packaged file that contains any of ``words`` (exact bytes), with the first match in context."""
    pattern = re.compile(b"|".join(re.escape(word.encode()) for word in words))
    problems = []
    for path in paths:
        data = searchable(folder / path)
        found = [match.group().decode() for match in pattern.finditer(data)]
        if found:
            first = pattern.search(data).start()
            context = data[max(0, first - 40) : first + 40].decode("utf-8", "backslashreplace")
            counts = ", ".join(f"{word!r} x{found.count(word)}" for word in dict.fromkeys(found))
            problems.append(f"{path} contains {counts}, e.g. ...{context!r}...")
    return problems


def package_hf(release, repo_id: str, card: dict, example_image: str | None = None, checks: list[dict] | None = None) -> list[str]:
    """Write ``README.md`` and ``predict.py`` into the release, check it, print the upload command.

    ONNX graphs lose torch's stack traces (:func:`~mini_trainer.release.build.strip_onnx_file`); no packaged file may
    then contain ``/home/``, the home folder or a word of the card's ``forbid`` list.

    ``checks`` are further checks of the shipped ``predict.py`` (``description``, ``images``, ``framing``,
    ``top1_agreement``, ``max_abs_diff``, optional ``quantity`` (default ``logits``) and ``note``), kept in
    ``verification.json`` (a check with the
    same description replaces the old one) and listed in the card's Verification section.
    Returns the problems that block a release (an empty list means ready).
    """
    folder = Path(release)
    config = json.loads((folder / "config.json").read_text())
    verification_path = folder / "verification.json"
    verification = json.loads(verification_path.read_text()) if verification_path.exists() else {}
    local_examples = [p for p in verification.get("example_images", []) if Path(p).is_absolute()]
    if local_examples:  # older verify runs recorded absolute paths
        verification["example_images"] = [Path(p).name for p in verification["example_images"]]  # names only
        verification_path.write_text(json.dumps(verification, indent=2) + "\n")
    if checks and verification:
        required = ("description", "images", "framing", "top1_agreement", "max_abs_diff")
        for check in checks:
            if missing := [key for key in required if key not in check]:
                raise ValueError(f"check {check.get('description', '?')!r} lacks {missing}")
        new = {check["description"] for check in checks}
        verification["extra_checks"] = [c for c in verification.get("extra_checks", []) if c["description"] not in new] + checks
        verification_path.write_text(json.dumps(verification, indent=2) + "\n")
    for name in [*card.get("license_files", []), *([card["pipeline_image"]] if card.get("pipeline_image") else [])]:
        shutil.copyfile(name, folder / Path(name).name)
    shutil.copyfile(Path(__file__).with_name("standalone.py"), folder / "predict.py")
    for path in sorted(folder.rglob("*.onnx")):  # releases exported before export stripped them
        if removed := strip_onnx_file(path):
            print(f"{path.name}: removed {removed:,} stack traces (paths of the exporting machine)")
    write_config(folder, config)  # file hashes now include predict.py and any licence files
    (folder / "README.md").write_text(model_card(config, verification, card, folder))
    write_config(folder, config)

    problems = [f"card field missing: {key}" for key in REQUIRED if key not in card]
    if not verification:
        problems.append("no verification.json: run `mt_release verify` first")
    elif not verification.get("pass"):
        problems.append("verification failed")
    missing = [path for path in config["files"] if not (folder / path).is_file()]
    caches = sorted(path for path in config["files"] if "__pycache__/" in path or path.endswith(".pyc"))
    problems += [f"bytecode cache in the release (importing predict.py from it writes one; use python -B): {path}" for path in caches]
    problems += [f"missing file: {path}" for path in missing]
    words = list(dict.fromkeys(["/home/", str(Path.home()), *card.get("forbid", [])]))
    problems += forbidden_text(folder, [p for p in [*config["files"], "config.json"] if p not in missing], words)
    image = example_image or next((p for p in local_examples if Path(p).is_file()), None)
    failure = check_predict_runs(folder, image) if image else "no example image to run it on: pass --example-image"
    if failure:
        problems.append(f"predict.py did not run standalone: {failure}")
    print(f"\nTo upload (the owner runs this; nothing has been uploaded):\n  hf upload {repo_id} {folder} . --repo-type model")
    print("Ready." if not problems else "Not ready:\n  - " + "\n  - ".join(problems))
    return problems
