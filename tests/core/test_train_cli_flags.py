"""Store-true training flags must not override a config file's value when they are omitted."""

import pytest

from mini_trainer.train import cli

FLAGS = {"compile": "--compile", "compile_optimizer": "--compile-optimizer", "optimizer_cudagraphs": "--optimizer-cudagraphs"}


@pytest.mark.parametrize("key", FLAGS)
@pytest.mark.parametrize("config_value,flag,expected", [(True, False, True), (None, True, True), (None, False, False)])
def test_flag_resolves_from_config_or_command_line(monkeypatch, tmp_path, key, config_value, flag, expected):
    config = tmp_path / "config.yaml"
    config.write_text("" if config_value is None else f"{key}: {str(config_value).lower()}\n")
    argv = ["mt_train", "--config", str(config), "--input", "data", "--name", "run", *([FLAGS[key]] if flag else [])]
    monkeypatch.setattr("sys.argv", argv)
    assert cli()[key] is expected
