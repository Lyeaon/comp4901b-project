"""TRL version-compatibility shims (no GPU, no model)."""
import dataclasses

from vrag.config import (
    build_config,
    build_grpo_config,
    build_sft_config,
    supports_grpo_loss_type,
    trainer_tokenizer_kw,
)


@dataclasses.dataclass
class NewSFT:
    output_dir: str = "out"
    max_length: int = 1024


@dataclasses.dataclass
class OldSFT:
    output_dir: str = "out"
    max_seq_length: int = 1024


@dataclasses.dataclass
class FakeGRPO:
    output_dir: str = "out"
    loss_type: str = "grpo"
    max_prompt_length: int = 512


class NewTrainer:
    def __init__(self, processing_class=None):
        self.processing_class = processing_class


class OldTrainer:
    def __init__(self, tokenizer=None):
        self.tokenizer = tokenizer


class WrappedTrainer:
    def __init__(self, *args, **kwargs):
        self.kwargs = kwargs


class DrGrpoTrainer:
    def __init__(self, loss_type=None):
        self.loss_type = loss_type
        # implementation marker: the real check greps this source
        self.supported = "dr_grpo"


class PlainGrpoTrainer:
    def __init__(self, loss_type=None):
        self.loss_type = loss_type


def test_build_config_drops_unknown_fields():
    cfg = build_config(NewSFT, output_dir="x", max_length=512, num_train_epochs=3)
    assert cfg.output_dir == "x"
    assert cfg.max_length == 512


def test_build_sft_config_prefers_max_length():
    cfg = build_sft_config(NewSFT, 512, output_dir="x")
    assert cfg.max_length == 512


def test_build_sft_config_falls_back_to_max_seq_length():
    cfg = build_sft_config(OldSFT, 512, output_dir="x")
    assert cfg.max_seq_length == 512


def test_trainer_tokenizer_kw_picks_processing_class():
    tok = object()
    assert trainer_tokenizer_kw(NewTrainer, tok) == {"processing_class": tok}


def test_trainer_tokenizer_kw_picks_tokenizer():
    tok = object()
    assert trainer_tokenizer_kw(OldTrainer, tok) == {"tokenizer": tok}


def test_trainer_tokenizer_kw_supports_wrappers_with_kwargs():
    tok = object()
    assert trainer_tokenizer_kw(WrappedTrainer, tok) == {"processing_class": tok}


def test_supports_grpo_loss_type_probes_implementation():
    assert supports_grpo_loss_type(DrGrpoTrainer, "dr_grpo")
    assert not supports_grpo_loss_type(PlainGrpoTrainer, "dr_grpo")


def test_build_grpo_config_drops_unimplemented_loss_type():
    cfg = build_grpo_config(
        FakeGRPO, PlainGrpoTrainer, output_dir="x", loss_type="dr_grpo", max_prompt_length=256
    )
    assert cfg.loss_type == "grpo"  # default kept
    assert cfg.max_prompt_length == 256


def test_build_grpo_config_keeps_supported_loss_type():
    cfg = build_grpo_config(FakeGRPO, DrGrpoTrainer, output_dir="x", loss_type="dr_grpo")
    assert cfg.loss_type == "dr_grpo"


def test_build_grpo_config_filters_removed_fields():
    """TRL 1.x removed max_prompt_length; the shim must not crash."""
    cfg = build_grpo_config(NewSFT, None, output_dir="x", max_prompt_length=256)
    assert cfg.output_dir == "x"


def test_installed_trl_uses_processing_class():
    trl = __import__("trl")
    tok = object()
    assert "processing_class" in trainer_tokenizer_kw(trl.SFTTrainer, tok)
    assert "processing_class" in trainer_tokenizer_kw(trl.GRPOTrainer, tok)


def test_as_messages_normalises_numpy_and_json():
    import json

    import numpy as np

    from vrag.prompts import as_messages

    cell = np.array([{"role": "user", "content": "hi"}], dtype=object)
    assert as_messages(cell) == [{"role": "user", "content": "hi"}]
    assert as_messages(json.dumps([{"role": "user", "content": "hi"}])) == [
        {"role": "user", "content": "hi"}
    ]


def test_render_texts_accepts_parquet_cell():
    """Regression: transformers 5.x rejects a numpy array of dicts."""
    import numpy as np
    import pandas as pd

    from vrag.train_sft import render_texts

    class StrictTok:
        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
            if not isinstance(messages, list):
                raise TypeError(f"Chat messages should be dicts, got {type(messages)}")
            assert all(isinstance(m, dict) for m in messages)
            return "|".join(m["content"] for m in messages)

    cell = np.array(
        [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}],
        dtype=object,
    )
    df = pd.DataFrame({"messages": pd.Series([cell], dtype=object)})
    assert render_texts(df, StrictTok()) == ["s|u"]
