"""sync_batchnorm: DDP on CUDA converts BatchNorm to SyncBatchNorm unless the run opts out (config or flag)."""

from pathlib import Path

import pytest
import torch
from torch import nn

from mini_trainer import trainer


@pytest.mark.parametrize(
    "device,sync,expected", [("cuda:0", True, nn.SyncBatchNorm), ("cuda:0", False, nn.BatchNorm2d), ("cpu", True, nn.BatchNorm2d)]
)
def test_wrap_ddp_converts_batchnorm_only_when_asked(monkeypatch, device, sync, expected):
    calls = []
    monkeypatch.setattr(trainer, "DDP", lambda model, **kwargs: calls.append(kwargs) or model)
    model = trainer.wrap_ddp(nn.Sequential(nn.Conv2d(3, 4, 3), nn.BatchNorm2d(4)), torch.device(device), sync_batchnorm=sync)
    assert type(model[1]) is expected
    assert calls == [
        {
            "device_ids": [0] if device == "cuda:0" else None,
            "find_unused_parameters": True,
            "gradient_as_bucket_view": True,
            "broadcast_buffers": False,
        }
    ]


@pytest.mark.parametrize("config_line,flag,expected", [("", False, True), ("sync_batchnorm: false\n", False, False), ("", True, False)])
def test_sync_batchnorm_resolves_from_config_or_flag(monkeypatch, tmp_path, config_line, flag, expected):
    from mini_trainer.train import cli

    preset = Path(__file__).resolve().parents[2] / "dev" / "lepinet" / "lepinet-BU.yaml"
    config = tmp_path / "config.yaml"
    config.write_text(preset.read_text() + config_line)
    argv = ["mt_train", "--config", str(config), "--input", "data.parquet", *(["--no-sync-batchnorm"] if flag else [])]
    monkeypatch.setattr("sys.argv", argv)
    assert cli()["sync_batchnorm"] is expected
