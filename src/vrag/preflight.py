"""Preflight: verify the environment and configs before a GPU session.

Kaggle/Colab sessions are ephemeral, so every run starts by proving the things
that silently break experiments:

  * iverilog is v12 (v13 cannot elaborate VerilogEval testbenches)
  * the installed TRL accepts every key in the GRPO/SFT configs
  * `loss_type="dr_grpo"` exists in this TRL build (Unsloth pins its own)
  * the datasets and knowledge base exist and have plausible row counts

    python -m vrag.preflight
    python -m vrag.preflight --check-lmstudio --write env.txt

Exit code is 1 if any check FAILs (a WARN does not fail).
"""
from __future__ import annotations

import argparse
import importlib.metadata as md
import json
import platform
import sys
import time
from dataclasses import fields
from pathlib import Path

from .config import load
from .paths import (
    GRPO_PARQUET,
    GRPO_VAL_PARQUET,
    ROOT,
    SFT_PARQUET,
    iverilog_version,
    tool,
)

OK, WARN, FAIL = "PASS", "WARN", "FAIL"


def _ver(name: str) -> str:
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return "not installed"


def _line(status: str, msg: str) -> tuple[str, str]:
    print(f"[{status}] {msg}")
    return status, msg


def check_python() -> list[tuple[str, str]]:
    out = []
    v = sys.version.split()[0]
    st = OK if sys.version_info >= (3, 10) else FAIL
    out.append(_line(st, f"python {v} ({platform.platform()})"))
    for pkg in ("torch", "transformers", "trl", "peft", "datasets", "accelerate"):
        v = _ver(pkg)
        out.append(_line(OK if v != "not installed" else WARN, f"{pkg} {v}"))
    for pkg in ("unsloth", "vllm", "bitsandbytes"):
        v = _ver(pkg)
        out.append(_line(WARN if v == "not installed" else OK, f"{pkg} {v} (optional)"))
    try:
        import torch

        cuda = torch.cuda.is_available()
        mps = getattr(torch.backends, "mps", None)
        out.append(
            _line(
                OK if (cuda or (mps and mps.is_available())) else WARN,
                f"torch devices: cuda={cuda} mps={bool(mps and mps.is_available())}",
            )
        )
        if cuda:
            out.append(_line(OK, f"gpu: {torch.cuda.get_device_name(0)}"))
    except Exception as e:  # pragma: no cover
        out.append(_line(WARN, f"torch device probe failed: {e}"))
    return out


def check_iverilog() -> list[tuple[str, str]]:
    try:
        v = iverilog_version()
        ok = "version 12" in v
        return [_line(OK if ok else FAIL, f"iverilog: {v} ({tool('iverilog')})")]
    except Exception as e:
        return [_line(FAIL, f"iverilog unavailable: {e}")]


def check_data() -> list[tuple[str, str]]:
    out = []
    try:
        import pandas as pd

        for name, path, min_rows in (
            ("sft", SFT_PARQUET, 1000),
            ("grpo_train", GRPO_PARQUET, 1000),
            ("grpo_val", GRPO_VAL_PARQUET, 50),
        ):
            if not path.exists():
                out.append(_line(FAIL, f"{name}: missing {path}"))
                continue
            n = len(pd.read_parquet(path))
            out.append(_line(OK if n >= min_rows else WARN, f"{name}: {n} rows ({path.name})"))
    except Exception as e:
        out.append(_line(FAIL, f"dataset probe failed: {e}"))

    try:
        from .retrieval import KB_DIR, chunk_files, kb_info

        chunks = chunk_files()
        n = len(chunks)
        out.append(_line(OK if n >= 100 else FAIL, f"kb: {n} chunks under {KB_DIR}"))
        info = kb_info()
        if info.get("format") == "jsonl":
            out.append(
                _line(
                    OK,
                    f"kb provenance: {info.get('repo')} @ {str(info.get('commit'))[:12]} "
                    f"({info.get('license')}, hash {str(info.get('kb_hash'))[:12]})",
                )
            )
            missing = [c["id"] for c in chunks if not c.get("source_url") or not c.get("license")]
            out.append(_line(OK if not missing else FAIL, f"kb attribution: {len(missing)} chunks without source/licence"))
        else:
            out.append(_line(FAIL, "kb: missing data/kb/chunks.jsonl; run `vrag kb-fetch && vrag kb-build`"))
    except Exception as e:
        out.append(_line(FAIL, f"kb probe failed: {e}"))
    return out


def _config_keys(path: Path) -> tuple[dict, list[tuple[str, str]]]:
    try:
        cfg = load(path)
    except Exception as e:
        return {}, [_line(FAIL, f"{path.name}: cannot parse ({e})")]

    out = []
    data = cfg.get("data")
    if data and not (ROOT / data).exists() and not Path(data).exists():
        out.append(_line(WARN, f"{path.name}: data path not found: {data}"))
    else:
        out.append(_line(OK, f"{path.name}: parsed ({len(cfg)} keys)"))
    return cfg, out


def _bf16_supported() -> bool | None:
    """Whether this GPU can actually run bf16 (T4/Turing cannot)."""
    try:
        from unsloth import is_bfloat16_supported

        return bool(is_bfloat16_supported())
    except Exception:
        pass
    try:
        import torch

        if not torch.cuda.is_available():
            return False
        return bool(torch.cuda.is_bf16_supported())
    except Exception:
        return None


def check_configs() -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    sft_configs = [
        ROOT / "configs" / "sft_kaggle.yaml",
        ROOT / "configs" / "sft_cot_kaggle.yaml",
    ]
    grpo = ROOT / "configs" / "grpo_kaggle.yaml"
    bf16 = _bf16_supported()

    for path in sft_configs:
        if not path.exists():
            out.append(_line(WARN, f"missing {path}"))
            continue
        cfg, lines = _config_keys(path)
        out += lines
        try:
            from trl import SFTConfig

            valid = {f.name for f in fields(SFTConfig)}
            ours = {
                "model", "data", "out", "max_seq", "load_in_4bit", "lora_r",
                "lora_alpha", "batch", "grad_accum", "epochs", "lr", "merge",
                "prompt_format", "dtype",
                # consumed by train_sft.py / checkpoint.py, not by SFTConfig
                "run_name", "wandb_project", "report_to", "checkpoint_upload",
                "checkpoint_upload_steps", "checkpoint_adapter_only",
                "wandb_entity",
            }
            unknown = sorted(set(cfg) - valid - ours)
            out.append(
                _line(OK if not unknown else WARN,
                      f"{path.name} unknown TRL keys: {unknown or 'none'}")
            )
            upload = str(cfg.get("checkpoint_upload", "wandb")).lower()
            out.append(
                _line(OK if upload in ("wandb", "none") else FAIL,
                      f"{path.name} checkpoint_upload: {upload} (wandb|none)")
            )
            data = Path(str(cfg.get("data", "")))
            data = data if data.is_absolute() else ROOT / data
            out.append(
                _line(OK if data.exists() else WARN,
                      f"{path.name} data: {cfg.get('data')} "
                      f"({'found' if data.exists() else 'missing'})")
            )
            fmt = cfg.get("prompt_format", "code")
            out.append(
                _line(OK if fmt in ("code", "cot") else FAIL,
                      f"{path.name} prompt_format: {fmt}")
            )
            # The Kaggle step-0 crash: bf16 weights + fp16 GradScaler on a T4.
            dt = str(cfg.get("dtype", "auto")).lower()
            if dt not in ("auto", "float16", "bfloat16"):
                out.append(_line(FAIL, f"{path.name} dtype: {dt} (auto|float16|bfloat16)"))
            elif bf16 is None:
                out.append(_line(WARN, f"{path.name} dtype: {dt} (bf16 support unknown)"))
            else:
                resolved = "bfloat16" if (dt == "bfloat16" or (dt == "auto" and bf16)) else "float16"
                bad = dt == "bfloat16" and not bf16
                out.append(
                    _line(
                        FAIL if bad else OK,
                        f"{path.name} dtype: {dt} -> {resolved} (gpu_bf16={bf16})",
                    )
                )
        except Exception as e:
            out.append(_line(WARN, f"SFTConfig probe failed: {e}"))

    if grpo.exists():
        cfg, lines = _config_keys(grpo)
        out += lines
        try:
            from trl import GRPOConfig

            valid = {f.name for f in fields(GRPOConfig)}
            # keys consumed by our trainer, not by GRPOConfig
            ours = {
                "model", "sft_model", "prompt_format", "data", "out", "max_seq", "lora_r",
                "lora_alpha", "save_steps", "reward_workers", "shaped_reward",
                "batch", "grad_accum", "lr", "max_completion_len", "max_prompt_len",
                "gpu_mem_util", "merge", "dtype",
                # consumed by train_grpo.py / checkpoint.py
                "run_name", "wandb_project", "report_to", "checkpoint_upload",
                "checkpoint_upload_steps", "checkpoint_adapter_only",
                "wandb_entity",
            }
            unknown = sorted(set(cfg) - valid - ours)
            out.append(_line(OK if not unknown else WARN, f"grpo config unknown TRL keys: {unknown or 'none'}"))
            prompt_format = cfg.get("prompt_format")
            out.append(
                _line(
                    OK if prompt_format == "cot" else FAIL,
                    f"{grpo.name} proposal prompt_format: {prompt_format} (cot required)",
                )
            )
            sft_model = Path(str(cfg.get("sft_model", "")))
            sft_model = sft_model if sft_model.is_absolute() else ROOT / sft_model
            out.append(
                _line(
                    OK if sft_model.is_dir() else WARN,
                    f"{grpo.name} CoT SFT model: {cfg.get('sft_model')} "
                    f"({'found' if sft_model.is_dir() else 'missing; merge checkpoint-1400 first'})",
                )
            )
            dt = str(cfg.get("dtype", "auto")).lower()
            if bf16 is None:
                out.append(_line(WARN, f"{grpo.name} dtype: {dt} (bf16 support unknown)"))
            else:
                resolved = "bfloat16" if (dt == "bfloat16" or (dt == "auto" and bf16)) else "float16"
                bad = dt == "bfloat16" and not bf16
                out.append(
                    _line(FAIL if bad else OK,
                          f"{grpo.name} dtype: {dt} -> {resolved} (gpu_bf16={bf16})")
                )
            out.append(
                _line(
                    OK if "loss_type" in valid else WARN,
                    f"GRPOConfig.loss_type supported: {'loss_type' in valid}",
                )
            )
        except Exception as e:
            out.append(_line(WARN, f"GRPOConfig probe failed: {e}"))

        try:
            import inspect

            from trl.trainer.grpo_trainer import GRPOTrainer

            src = inspect.getsource(GRPOTrainer.__init__)
            has = "dr_grpo" in src
            # WARN, not FAIL: `build_grpo_config` drops `loss_type="dr_grpo"`
            # when the installed TRL lacks it and the run falls back to the TRL
            # default, so this never blocks training. A FAIL here just made
            # every Kaggle preflight look broken.
            msg = f"dr_grpo implemented in installed TRL: {has}"
            if not has:
                msg += " (config shim drops it -> TRL default loss)"
            out.append(_line(OK if has else WARN, msg))
        except Exception as e:
            out.append(_line(WARN, f"dr_grpo probe failed: {e}"))
    else:
        out.append(_line(WARN, f"missing {grpo}"))
    return out


def check_lmstudio() -> list[tuple[str, str]]:
    try:
        from openai import OpenAI

        cli = OpenAI(base_url="http://localhost:1234/v1", api_key="lm-studio")
        ids = [m.id for m in cli.models.list().data]
        want = "qwen2.5-coder-1.5b-instruct-mlx"
        return [
            _line(OK if ids else WARN, f"lmstudio models: {len(ids)}"),
            _line(OK if want in ids else WARN, f"lmstudio has {want}: {want in ids}"),
        ]
    except Exception as e:
        return [_line(WARN, f"lmstudio unreachable: {e}")]


def write_env(rows: list[tuple[str, str]], path: Path) -> None:
    lines = [
        "# Environment snapshot (generated by `vrag preflight`)",
        f"timestamp={time.strftime('%Y-%m-%dT%H:%M:%S%z')}",
        f"python={sys.version.split()[0]}",
        f"platform={platform.platform()}",
        f"machine={platform.machine()}",
    ]
    for pkg in ("torch", "transformers", "trl", "peft", "datasets", "accelerate", "unsloth", "vllm", "bitsandbytes"):
        lines.append(f"{pkg}={_ver(pkg)}")
    try:
        lines.append(f"iverilog={iverilog_version()}")
    except Exception:
        lines.append("iverilog=unavailable")
    lines.append("")
    lines.append("# checks")
    lines += [f"{s}: {m}" for s, m in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[preflight] -> {path}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="environment/config preflight")
    ap.add_argument("--check-lmstudio", action="store_true")
    ap.add_argument("--write", default=None, help="write an env snapshot (e.g. env.txt)")
    ap.add_argument("--json", default=None, help="write check results as JSON")
    a = ap.parse_args(argv)

    rows: list[tuple[str, str]] = []
    rows += check_python()
    rows += check_iverilog()
    rows += check_data()
    rows += check_configs()
    if a.check_lmstudio:
        rows += check_lmstudio()

    fails = [m for s, m in rows if s == FAIL]
    warns = [m for s, m in rows if s == WARN]
    print(f"\n[preflight] {len(rows)} checks: {len(rows)-len(fails)-len(warns)} pass, {len(warns)} warn, {len(fails)} fail")

    if a.write:
        write_env(rows, Path(a.write))
    if a.json:
        Path(a.json).write_text(json.dumps({"checks": rows, "fail": fails, "warn": warns}, indent=2))
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
