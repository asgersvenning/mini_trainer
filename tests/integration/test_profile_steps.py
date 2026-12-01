"""Opt-in ``profile_steps``: a benchmark window of training steps, then the run stops without evaluation or weights."""

import json

import pytest
import torch

import mini_trainer.trainer as trainer_module
from mini_trainer.logging import configure_loggers
from mini_trainer.modeling import Classifier
from mini_trainer.train import main
from mini_trainer.training.profiling import SECTIONS, StepProfile
from tests.integration.test_integration_train import MockBuilder, TinyMockModel


class HeadMockModel(TinyMockModel):
    """TinyMockModel with a mini_trainer Classifier head, so the profile splits backbone and head."""

    def __init__(self):
        super().__init__()
        self.fc = Classifier(4, 2, hidden=False)


def run(tmp_path, name, **kwargs):
    for label in ("class_a", "class_b"):
        (tmp_path / "data" / label).mkdir(parents=True, exist_ok=True)
    main(
        input=str(tmp_path / "data"),
        output=str(tmp_path / "output"),
        epochs=2,
        device="cpu",
        name=name,
        builder=MockBuilder,
        model_builder_kwargs={"model_type": HeadMockModel(), "pretrained": False},
        dataloader_builder_kwargs={"batch_size": 4},
        logger_builder_kwargs={"verbose": False, "logger_cls": configure_loggers()},
        ema=False,
        seed=42,
        **kwargs,
    )


def test_profile_steps_times_the_window_and_stops(tmp_path, monkeypatch):
    profiles = []

    class Recorded(StepProfile):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            profiles.append(self)

    monkeypatch.setattr(trainer_module, "StepProfile", Recorded)
    run(tmp_path, "profiled", dtype="float32", profile_steps=[2, 5, 2])

    (profile,) = profiles
    report = profile.report
    assert profile.done and report["steps"] == 5 and report["images"] == 20  # 10 batches of 4 per epoch
    assert report["img_per_s"] > 0 and torch.isfinite(torch.tensor(report["loss"]))
    assert set(report["cpu_ms"]) == set(SECTIONS)  # the head's hooks split the forward
    assert "trace_table" in report and len(profile.lines()) == 3
    weights = tmp_path / "output" / "profiled" / "weights"
    assert (weights / "profile_trace.json").is_file()
    losses = json.loads((weights / "profile_losses.json").read_text())["losses"]
    assert len(losses) == 7 and abs(sum(losses[2:]) / 5 - report["loss"]) < 1e-5  # warm-up and window, step by step
    assert not any(p.name.endswith((".pt", ".pth")) for p in weights.iterdir())  # no checkpoint, best or final weights


def test_profile_steps_must_fit_in_one_epoch(tmp_path):
    with pytest.raises(ValueError, match="do not fit in one epoch"):
        run(tmp_path, "too_long", dtype="float32", profile_steps=[8, 5])


def test_disabled_scaler_is_refused_for_float16(tmp_path):
    with pytest.raises(ValueError, match="float16 training needs the gradient scaler"):
        run(tmp_path, "fp16", dtype="float16", scaler_builder_kwargs={"enabled": False})
