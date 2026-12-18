"""Tiny config helper: YAML -> attribute dict with defaults."""
from __future__ import annotations

import yaml
from pathlib import Path


class Cfg(dict):
    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError as e:
            raise AttributeError(k) from e

    def __setattr__(self, k, v):
        self[k] = v


def load(path: str | Path) -> Cfg:
    with open(path) as f:
        return Cfg(yaml.safe_load(f) or {})


def merge(base: Cfg, override: dict) -> Cfg:
    out = Cfg(base)
    out.update({k: v for k, v in override.items() if v is not None})
    return out


def build_config(cls, **kwargs):
    """Instantiate a TRL/HF config across version differences.

    TRL renamed and removed fields between 0.2x and 1.x (e.g. max_prompt_length
    no longer exists in GRPOConfig 1.x). Unsloth pins its own TRL version, so we
    filter to the fields this install actually has instead of hard-coding one
    version's signature.
    """
    from dataclasses import fields

    valid = {f.name for f in fields(cls)}
    kept = {k: v for k, v in kwargs.items() if k in valid}
    dropped = sorted(set(kwargs) - set(kept))
    if dropped:
        print(f"[config] {cls.__name__}: ignoring unsupported fields {dropped}")
    return cls(**kept)


def build_sft_config(cls, max_seq: int, **kwargs):
    """SFTConfig across TRL versions: max_length (1.x) vs max_seq_length (0.2x)."""
    from dataclasses import fields

    valid = {f.name for f in fields(cls)}
    if "max_length" in valid:
        kwargs["max_length"] = max_seq
    elif "max_seq_length" in valid:
        kwargs["max_seq_length"] = max_seq
    else:
        print("[config] SFTConfig has no max_length/max_seq_length; length is unset")
    return build_config(cls, **kwargs)


def trainer_tokenizer_kw(trainer_cls, tokenizer) -> dict:
    """Select the tokenizer keyword, including wrapped trainers that forward kwargs."""
    import inspect

    params = inspect.signature(trainer_cls.__init__).parameters
    if "processing_class" in params:
        return {"processing_class": tokenizer}
    if "tokenizer" in params:
        return {"tokenizer": tokenizer}
    if any(param.kind is inspect.Parameter.VAR_KEYWORD for param in params.values()):
        return {"processing_class": tokenizer}
    print(f"[config] {trainer_cls.__name__}: no tokenizer argument found")
    return {}


def supports_grpo_loss_type(trainer_cls, value: str = "dr_grpo") -> bool:
    """True when this GRPOTrainer build actually implements `loss_type=value`.

    GRPOConfig may advertise the field while the trainer silently falls back to
    another loss, so probe the implementation rather than the dataclass.
    """
    import inspect

    try:
        src = inspect.getsource(trainer_cls.__init__)
    except (OSError, TypeError):  # pragma: no cover - C extension / frozen build
        return False
    return value in src


def build_grpo_config(cls, trainer_cls=None, **kwargs):
    """GRPOConfig across TRL versions: filter fields, drop unimplemented loss_type."""
    loss_type = kwargs.get("loss_type")
    if loss_type and trainer_cls is not None:
        if not supports_grpo_loss_type(trainer_cls, loss_type):
            print(f"[config] {trainer_cls.__name__}: loss_type={loss_type!r} not implemented, using default")
            kwargs.pop("loss_type")
    return build_config(cls, **kwargs)
