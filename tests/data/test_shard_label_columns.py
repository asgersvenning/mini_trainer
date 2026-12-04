"""Opt-in label columns (``label_columns``) and rows left out by their leaf class (``drop_unknown``) of a shard set."""

import json
from collections import Counter

import pytest
import torch
from torch.utils.data import DataLoader

from mini_trainer.data import ShardDataset, ShardError
from tests.data.test_shard_sampling import SIZES, build_skewed, first_byte, labels_of, make, stream_ids
from tests.data.test_shards import build, spec

pytest.importorskip("pyarrow")
KEPT = {c: n for c, n in SIZES.items() if c != 1}  # class 1 (50 samples) is outside the specification


def spec_without_1():
    levels = spec()
    del levels["0"]["1"]
    return levels


def dropping(root, power=0.5, train=True, **kwargs):
    return ShardDataset(
        root, "train", first_byte, spec_without_1(), 1, train=train, multilabel=True, class_sampling_power=power if train else 0.0,
        drop_unknown=True, **kwargs,
    )  # fmt: skip


@pytest.mark.parametrize("order", ["shard", "spread"])
def test_training_draws_only_kept_rows_and_an_epoch_holds_as_many_draws_as_kept_rows(tmp_path, order):
    root = build_skewed(tmp_path / "s")
    ds = dropping(root, draw_order=order)
    assert ds.dropped == SIZES[1] and len(ds) == sum(KEPT.values())
    for epoch in (0, 1):
        labels = labels_of(ds, epoch)
        assert len(labels) == sum(KEPT.values()) and set(labels) <= set(KEPT)
        assert labels_of(dropping(root, draw_order=order), epoch) == labels  # deterministic
    spawned = Counter(int(label[0]) for _, label in DataLoader(ds, batch_size=None, num_workers=2, multiprocessing_context="spawn"))
    assert spawned == Counter(labels_of(ds, 1))


def test_evaluation_reads_every_kept_row_once_and_prediction_keeps_every_row(tmp_path):
    root = build_skewed(tmp_path / "s")
    ds = dropping(root, train=False)
    assert Counter(int(label[0]) for _, label in DataLoader(ds, batch_size=None, num_workers=2)) == Counter(KEPT)
    keyed = ShardDataset(root, "train", first_byte, spec_without_1(), 1, train=False, multilabel=True, with_keys=True, drop_unknown=True)
    assert Counter(label[0] for _, label, _ in keyed) == Counter({str(c): n for c, n in SIZES.items()})


def test_a_set_without_unknown_rows_is_read_exactly_as_without_the_option(tmp_path):
    root = build_skewed(tmp_path / "s")
    for order in ("shard", "spread"):
        same = make(root, 0.5, draw_order=order, drop_unknown=True)
        assert same.dropped == 0 and stream_ids(same, 0) == stream_ids(make(root, 0.5, draw_order=order), 0)
    plain = ShardDataset(root, "train", first_byte, spec(), 1, train=False, multilabel=True)
    same = ShardDataset(root, "train", first_byte, spec(), 1, train=False, multilabel=True, drop_unknown=True)
    assert same.positions is None and [int(x[1][0]) for x in same] == [int(x[1][0]) for x in plain]


def test_dropping_is_refused_where_it_is_undefined_and_unknown_rows_still_raise_without_it(tmp_path):
    root = build_skewed(tmp_path / "s")
    with pytest.raises(ValueError, match="class_sampling_power"):
        dropping(root, power=0.0)
    with pytest.raises(ValueError, match="virtual epochs"):
        dropping(root, train=False, virtual_epochs=2)
    with pytest.raises(ShardError, match="not in the class specification"):
        list(ShardDataset(root, "train", first_byte, spec_without_1(), 1, train=False, multilabel=True))
    higher = spec_without_1()
    del higher["1"]["2"]  # genus of class 2: a kept leaf with an unknown higher rank
    with pytest.raises(ShardError, match="higher ranks outside"):
        list(ShardDataset(root, "train", first_byte, higher, 1, train=False, multilabel=True, drop_unknown=True))


def test_label_columns_select_the_ranks_by_name(tmp_path):
    root = build_skewed(tmp_path / "s")
    upper = {"0": {str(i): i for i in range(7)}, "1": {str(i): i for i in range(3)}}
    ds = ShardDataset(root, "train", first_byte, upper, 1, train=False, multilabel=True, label_columns=["genusKey", "familyKey"])
    assert Counter(tuple(int(v) for v in label) for _, label in ds) == Counter({(c % 7, c % 7 % 3): n for c, n in SIZES.items()})
    with pytest.raises(ShardError, match="no label columns"):
        ShardDataset(root, "train", first_byte, upper, 1, train=False, label_columns=["orderKey"])


def test_lepinet_recipe_trains_on_upper_ranks_without_left_out_classes_and_predicts_every_row(tmp_path):
    from mini_trainer.hierarchical.integration import HierarchicalBuilder, HierarchicalResultCollector
    from mini_trainer.hierarchical.model import IndependentClassifier
    from mini_trainer.hierarchical.recipes import LepinetBuilder
    from mini_trainer.logging import configure_loggers
    from mini_trainer.predict import main as predict
    from mini_trainer.train import main as train
    from tests.integration.test_integration_train import TinyMockModel

    root, _ = build(tmp_path / "shards")
    genera = [str(g) for g in range(6)]  # genus 6 is left out: a family-leaf set without some families
    class_spec = tmp_path / "spec.json"
    class_spec.write_text(
        json.dumps(
            {
                "cls2idx": {"0": {g: i for i, g in enumerate(genera)}, "1": {str(i): i for i in range(3)}},
                "labels": {g: [g, str(int(g) % 3)] for g in genera},
                "num_classes": [6, 3],
            }
        )
    )
    loader = {"batch_size": 4, "num_workers": 0, "read_size": 12, "shard_shuffle_buffer": 4}
    loader["shard_label_columns"] = ["genusKey", "familyKey"]
    precision = torch.get_float32_matmul_precision()
    try:
        train(
            input=str(root), output=str(tmp_path / "out"), name="run", size=8, device="cpu", dtype="float32", seed=0, epochs=2,
            builder=LepinetBuilder, class_spec=str(class_spec),
            model_builder_kwargs={"model_type": TinyMockModel(), "pretrained": False, "cls": IndependentClassifier, "read_size": 12},
            dataloader_builder_kwargs={**loader, "class_sampling_power": 0.5, "shard_draw_order": "spread"},
            augmentation_builder_kwargs={"size": 8},
            optimizer_builder_kwargs={"optimizer_cls": torch.optim.AdamW, "lr": 1e-3, "weight_decay": 0.01, "backbone_lr": 1e-3},
            criterion_builder_kwargs={"weights": [1, 1]},
            regularizer_builder_kwargs={"strength": 0.0},
            lr_schedule_builder_kwargs={"warmup_epochs": 0.25, "start_factor": 0.01, "min_factor": 0.0, "pretrained_backbone": False},
            logger_builder_kwargs={"verbose": False, "macro_f1": True, "logger_cls": configure_loggers()},
        )  # fmt: skip
    finally:
        torch.set_float32_matmul_precision(precision)
    weights = tmp_path / "out" / "run" / "weights"
    assert torch.load(weights / "checkpoint_last.pth", weights_only=False)["epoch"] == 1
    predict(
        input=str(root), weights=str(next(weights.glob("*.pt"))), output=str(tmp_path / "out"), name="pred", shard_split="val",
        device="cpu", dtype="float32", class_spec=str(class_spec), builder=HierarchicalBuilder,
        collector_cls=HierarchicalResultCollector, collector_cls_kwargs={"scientific_names": False},
        model_builder_kwargs={"model_type": TinyMockModel(), "pretrained": False, "cls": IndependentClassifier},
        dataloader_builder_kwargs={**loader, "resize_method": "crop"},
    )  # fmt: skip
    rows = (tmp_path / "out" / "pred" / "mini_metric.csv").read_text().splitlines()
    assert len(rows) == 1 + 11 * 2  # every val row (left-out genus 6 included) at both ranks
    assert rows[1].startswith("0,s00053,0,4,")  # sample 53: genus 53 % 7 = 4, read from the genus column
