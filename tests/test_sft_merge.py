"""`vrag sft-merge` helpers: recover a killed run from its last checkpoint.

The Kaggle CoT run hit the 12 h cap at step 1,437 and left
`runs/sft_cot/checkpoint-1400` behind. Merging that adapter must not require
Unsloth (so the path logic is testable on the Mac), and it must find
`adapter_config.json` whether the user points at a Trainer checkpoint, our own
`adapter/` dir, or the config file itself.
"""
import json

import pytest

from vrag.train_sft import adapter_base_model, infer_max_seq, resolve_adapter_dir


def _write_adapter(path, base="unsloth/Qwen2.5-Coder-1.5B-Instruct"):
    path.mkdir(parents=True, exist_ok=True)
    (path / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": base, "r": 16}), encoding="utf-8"
    )
    (path / "adapter_model.safetensors").write_bytes(b"")
    return path


def test_resolve_checkpoint_root(tmp_path):
    ckpt = _write_adapter(tmp_path / "runs" / "sft_cot" / "checkpoint-1400")
    assert resolve_adapter_dir(ckpt) == ckpt


def test_resolve_nested_adapter_dir(tmp_path):
    root = tmp_path / "runs" / "sft_code_only"
    _write_adapter(root / "adapter")
    assert resolve_adapter_dir(root) == root / "adapter"


def test_resolve_accepts_config_file(tmp_path):
    ckpt = _write_adapter(tmp_path / "checkpoint-100")
    assert resolve_adapter_dir(ckpt / "adapter_config.json") == ckpt


def test_resolve_finds_deep_nesting(tmp_path):
    """Trainer sometimes writes `checkpoint-N/adapter/adapter_config.json`."""
    root = tmp_path / "checkpoint-200"
    _write_adapter(root / "extra" / "adapter")
    assert resolve_adapter_dir(root) == root / "extra" / "adapter"


def test_resolve_rejects_missing_and_wrong_file(tmp_path):
    with pytest.raises(SystemExit, match="no such checkpoint"):
        resolve_adapter_dir(tmp_path / "nope")
    wrong = tmp_path / "trainer_state.json"
    wrong.write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit, match="adapter_config.json"):
        resolve_adapter_dir(wrong)
    with pytest.raises(SystemExit, match="no adapter_config.json"):
        resolve_adapter_dir(tmp_path)


def test_adapter_base_model(tmp_path):
    ckpt = _write_adapter(tmp_path / "ckpt", base="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    assert adapter_base_model(ckpt) == "Qwen/Qwen2.5-Coder-1.5B-Instruct"


def test_adapter_base_model_requires_field(tmp_path):
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "adapter_config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit, match="base_model_name_or_path"):
        adapter_base_model(ckpt)


def test_infer_max_seq_from_run_train_meta(tmp_path):
    run = tmp_path / "runs" / "sft_cot"
    ckpt = _write_adapter(run / "checkpoint-1400")
    (run / "train_meta.json").write_text(json.dumps({"max_seq": 8192}), encoding="utf-8")
    assert infer_max_seq(ckpt) == 8192


def test_infer_max_seq_from_checkpoint_train_meta(tmp_path):
    ckpt = _write_adapter(tmp_path / "checkpoint-300")
    (ckpt / "train_meta.json").write_text(json.dumps({"max_seq": 2048}), encoding="utf-8")
    assert infer_max_seq(ckpt) == 2048


def test_infer_max_seq_defaults(tmp_path):
    ckpt = _write_adapter(tmp_path / "checkpoint-300")
    assert infer_max_seq(ckpt) == 8192
    assert infer_max_seq(ckpt, default=2048) == 2048


def test_sft_entry_points_fail_fast_without_unsloth(monkeypatch, tmp_path):
    """Local Mac has no unsloth: importing the module must work, calling must not.

    The import itself stays at module top level because Unsloth patches
    transformers/torch on import; only a missing package is tolerated.
    """
    import vrag.train_sft as ts

    cfg = tmp_path / "cfg.yaml"
    cfg.write_text("model: m\ndata: d\nout: o\n", encoding="utf-8")

    monkeypatch.setattr(ts, "unsloth", None)
    with pytest.raises(SystemExit, match="unsloth is not installed"):
        ts.main(["--config", str(cfg)])
    with pytest.raises(SystemExit, match="unsloth is not installed"):
        ts.merge_main(["--checkpoint", str(tmp_path / "checkpoint-1")])
