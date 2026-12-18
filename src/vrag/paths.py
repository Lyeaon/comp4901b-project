"""Paths and tool resolution.

Everything is env-overridable so the same code runs on macOS, Kaggle and Colab.
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

DATA = Path(os.environ.get("VRAG_DATA", ROOT / "data"))
RUNS = Path(os.environ.get("VRAG_RUNS", ROOT / "runs"))
THIRD = Path(os.environ.get("VRAG_THIRD", ROOT / "third_party"))

VERILOG_EVAL = THIRD / "verilog-eval"
SPEC2RTL = VERILOG_EVAL / "dataset_spec-to-rtl"

CODEV_DIR = DATA / "codev_r1"
SFT_JSONL = CODEV_DIR / "codev_r1_sft.jsonl"
RL_TRAIN = CODEV_DIR / "codev_r1_rl_train.parquet"
RL_VAL = CODEV_DIR / "codev_r1_rl_val.parquet"

# Derived artefacts
SFT_PARQUET = DATA / "sft_code_only.parquet"
SFT_COT_PARQUET = DATA / "sft_cot.parquet"
GRPO_PARQUET = DATA / "grpo_train.parquet"
GRPO_VAL_PARQUET = DATA / "grpo_val.parquet"
EVAL_SET = DATA / "verilogeval.json"

# Knowledge base: fetched upstream sources + the built chunk store
KB_SRC = DATA / "kb_src"
KB_DIR = DATA / "kb"
KB_CHUNKS = KB_DIR / "chunks.jsonl"
KB_MANIFEST = KB_DIR / "manifest.json"


def tool(name: str) -> str:
    """Resolve iverilog/vvp: env override > vendored v12 build > PATH.

    VerilogEval v2 requires iverilog v12; v13 fails to elaborate its testbenches.
    """
    env = os.environ.get(f"VRAG_{name.upper()}")
    if env:
        return env
    local = THIRD / "iverilog12" / "bin" / name
    if local.exists():
        return str(local)
    found = shutil.which(name)
    if found:
        return found
    raise FileNotFoundError(
        f"{name} not found. Install iverilog v12 or set VRAG_{name.upper()}."
    )


def iverilog_version() -> str:
    import subprocess

    out = subprocess.run([tool("iverilog"), "-V"], capture_output=True, text=True)
    return (out.stdout + out.stderr).splitlines()[0] if out.returncode == 0 else "unknown"


def ensure_dirs() -> None:
    for d in (DATA, RUNS, THIRD):
        d.mkdir(parents=True, exist_ok=True)
