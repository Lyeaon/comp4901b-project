"""dtype policy: the Kaggle step-0 crash (bf16 weights + fp16 GradScaler).

`train_sft.build_model` used `dtype=None`, so Unsloth loaded bf16 weights on a
T4 while `SFTConfig` ran with `fp16=True`. GradScaler then hit
`_amp_foreach_non_finite_check_and_unscale_cuda ... not implemented for
'BFloat16'` on the first `clip_grad_norm`. These tests pin the policy that keeps
the weight dtype and the amp flags in sync.
"""
import pytest

from vrag.train_sft import amp_flags, resolve_dtype, warmup_for


class FakeTorch:
    float16 = object()
    bfloat16 = object()


def test_auto_picks_fp16_when_bf16_unsupported():
    """T4 / Turing: no native bf16 -> fp16 weights."""
    assert resolve_dtype("auto", False, FakeTorch) is FakeTorch.float16


def test_auto_picks_bf16_when_supported():
    assert resolve_dtype("auto", True, FakeTorch) is FakeTorch.bfloat16


def test_explicit_dtype_overrides_detection():
    assert resolve_dtype("bfloat16", False, FakeTorch) is FakeTorch.bfloat16
    assert resolve_dtype("float16", True, FakeTorch) is FakeTorch.float16


def test_dtype_is_case_insensitive_and_defaults_to_auto():
    assert resolve_dtype("Float16", True, FakeTorch) is FakeTorch.float16
    assert resolve_dtype("", True, FakeTorch) is FakeTorch.bfloat16


def test_unknown_dtype_is_rejected():
    with pytest.raises(ValueError, match="auto|float16|bfloat16"):
        resolve_dtype("fp8", True, FakeTorch)


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_amp_flags_match_weight_dtype(dtype):
    """Exactly one of fp16/bf16, and it must be the weight dtype."""
    resolved = resolve_dtype(dtype, True, FakeTorch)
    flags = amp_flags(resolved, FakeTorch)
    assert sum(flags.values()) == 1
    assert flags["fp16"] is (resolved is FakeTorch.float16)
    assert flags["bf16"] is (resolved is FakeTorch.bfloat16)


def test_warmup_steps_from_max_steps():
    assert warmup_for(2500) == 75
    assert warmup_for(20) == 1
    assert warmup_for(0) == 0
    assert warmup_for(-1) == 0


def test_shipped_sft_configs_declare_dtype():
    """The YAML must state the policy, not rely on the old dtype=None default."""
    from vrag.config import load
    from vrag.paths import ROOT

    for name in ("sft_kaggle.yaml", "sft_cot_kaggle.yaml", "grpo_kaggle.yaml"):
        cfg = load(ROOT / "configs" / name)
        assert cfg.get("dtype") == "auto", name
