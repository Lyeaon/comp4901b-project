"""QLoRA SFT with Unsloth (Kaggle / Colab T4).

Why Unsloth here: 4-bit weights + fused kernels + smart gradient checkpointing.
On a T4 you must use fp16 (no bf16 on Turing); `is_bfloat16_supported()` handles it.

Usage (Kaggle):
    python -m vrag.cli sft --config configs/sft_kaggle.yaml
    python -m vrag.cli sft --config configs/sft_kaggle.yaml --limit 200 --max-steps 5
    python -m vrag.cli sft-merge --checkpoint runs/sft_cot/checkpoint-1400

Import order matters: `import unsloth` MUST run before `transformers`/`trl`/`torch`
are imported, because Unsloth patches them at import time (its own warning asks
for exactly this). That is why it stays at module top level instead of inside
`main()`. On the Mac Unsloth is not installed, so the import is guarded only for
the missing-package case; any other import error is re-raised. The GPU entry
points then fail fast with a clear message.
"""
from __future__ import annotations

# Unsloth patches transformers/torch on import; keep this before every other
# third-party import. Re-enable the float32 escape hatch only if a future
# Unsloth build reintroduces the "BF16 not implemented" error on a T4 -- the
# current fix is the explicit dtype + amp flags below, not this env var.
# import os
# os.environ["UNSLOTH_FORCE_FLOAT32"] = "1"
try:
    import unsloth  # noqa: F401  (imported for its side effects)
except ModuleNotFoundError as _e:  # local Mac: no GPU stack, helpers still tested
    if _e.name != "unsloth":
        raise
    unsloth = None  # type: ignore[assignment]

import argparse
import json
import os
from pathlib import Path

import torch

from .checkpoint import CheckpointCallback, CheckpointUploader, upload_interval
from .config import load
from .paths import RUNS

UNSLOTH_HINT = (
    "unsloth is not installed; SFT/merge need the Kaggle GPU image "
    "(run `bash scripts/kaggle_setup.sh` first). Local helpers are importable "
    "without it."
)

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def resolve_dtype(name: str, bf16_ok: bool, torch_mod):
    """Weight dtype for Unsloth, kept in sync with the trainer's amp flags.

    Kaggle/T4 failure this prevents: `dtype=None` let Unsloth load the weights in
    bfloat16 while `SFTConfig` ran with `fp16=True`. GradScaler then called
    `_amp_foreach_non_finite_check_and_unscale_cuda` on bf16 grads, which has no
    CUDA kernel, and training died on the first `clip_grad_norm` (step 0).
    """
    name = str(name or "auto").lower()
    if name == "auto":
        return torch_mod.bfloat16 if bf16_ok else torch_mod.float16
    if name == "float16":
        return torch_mod.float16
    if name == "bfloat16":
        return torch_mod.bfloat16
    raise ValueError(f"dtype must be auto|float16|bfloat16, got {name!r}")


def amp_flags(dtype, torch_mod) -> dict:
    """`SFTConfig` fp16/bf16 flags derived from the *weight* dtype."""
    if dtype is torch_mod.float16:
        return {"fp16": True, "bf16": False}
    if dtype is torch_mod.bfloat16:
        return {"fp16": False, "bf16": True}
    return {"fp16": False, "bf16": False}


def warmup_for(max_steps: int, ratio: float = 0.03) -> int:
    """LR warmup in steps. 0 when the run is epoch-bounded (ratio still applies)."""
    return max(1, int(ratio * max_steps)) if max_steps > 0 else 0


def build_model(cfg, dtype=None):
    from unsloth import FastLanguageModel

    model, tok = FastLanguageModel.from_pretrained(
        model_name=cfg.model,
        max_seq_length=cfg.max_seq,
        dtype=dtype,
        load_in_4bit=cfg.load_in_4bit,
        # Pin to one GPU: on Kaggle "T4 x2" device_map="auto" shards the model
        # across cards and bitsandbytes then fails with "Expected all tensors
        # to be on the same device".
        device_map={"": 0},
        use_gradient_checkpointing=True,    # "unsloth" might use bf16 offload
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=0.0,
        bias="none",
        target_modules=TARGETS,
        random_state=cfg.seed,
    )
    return model, tok


def render_texts(df, tok) -> list[str]:
    """Render each chat row with the model's template.

    Kept separate from `main` so the parquet -> text step is testable without
    Unsloth (see tests/test_config_compat.py).
    """
    from .prompts import as_messages

    return [
        tok.apply_chat_template(as_messages(m), tokenize=False, add_generation_prompt=False)
        for m in df["messages"]
    ]


def resolve_adapter_dir(path: str | Path) -> Path:
    """Return the directory that actually holds `adapter_config.json`.

    `Trainer` checkpoints (`runs/x/checkpoint-1400/`) and our own
    `runs/x/adapter/` layout both occur, and a user may pass either the
    directory or the config file itself.
    """
    p = Path(path)
    if p.is_file():
        if p.name != "adapter_config.json":
            raise SystemExit(f"[merge] expected adapter_config.json, got {p}")
        return p.parent
    if not p.is_dir():
        raise SystemExit(f"[merge] no such checkpoint: {p}")
    for rel in ("", "adapter", "lora"):
        cand = p / rel / "adapter_config.json"
        if cand.is_file():
            return cand.parent
    hits = sorted(p.glob("**/adapter_config.json"))
    if hits:
        return hits[0].parent
    raise SystemExit(f"[merge] no adapter_config.json under {p}")


def adapter_base_model(adapter_dir: str | Path) -> str:
    """Base model id recorded by PEFT when the adapter was saved."""
    cfg_path = Path(adapter_dir) / "adapter_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    base = cfg.get("base_model_name_or_path")
    if not base:
        raise SystemExit(f"[merge] {cfg_path} has no base_model_name_or_path")
    return str(base)


def infer_max_seq(adapter_dir: str | Path, default: int = 8192) -> int:
    """Prefer the `max_seq` the run was trained with (train_meta.json)."""
    d = Path(adapter_dir)
    for cand in (d.parent / "train_meta.json", d / "train_meta.json"):
        if cand.is_file():
            try:
                return int(json.loads(cand.read_text(encoding="utf-8"))["max_seq"])
            except (KeyError, ValueError, TypeError, json.JSONDecodeError):
                pass
    return default


def merge_main(argv: list[str] | None = None) -> int:
    """Merge a saved LoRA checkpoint into a standalone fp16 model.

    Used after a session dies at the 12 h cap: the last `checkpoint-N` is a
    full adapter, so merging costs minutes instead of re-training. This does
    not touch the training data and does not need a config file.
    """
    ap = argparse.ArgumentParser(prog="vrag sft-merge")
    ap.add_argument("--checkpoint", required=True,
                    help="runs/<run>/checkpoint-N, runs/<run>/adapter, or adapter_config.json")
    ap.add_argument("--out", default=None,
                    help="default: <checkpoint parent>/merged")
    ap.add_argument("--max-seq", type=int, default=0,
                    help="0 = read train_meta.json, else 8192")
    ap.add_argument("--dtype", default="auto",
                    help="auto|float16|bfloat16 (weights + merge precision)")
    a = ap.parse_args(argv)
    if unsloth is None:
        raise SystemExit(f"[merge] {UNSLOTH_HINT}")

    from unsloth import FastLanguageModel, is_bfloat16_supported

    adapter_dir = resolve_adapter_dir(a.checkpoint)
    base = adapter_base_model(adapter_dir)
    out = Path(a.out) if a.out else adapter_dir.parent / "merged"
    max_seq = a.max_seq or infer_max_seq(adapter_dir)
    dtype_name = str(a.dtype or "auto")
    dtype = resolve_dtype(dtype_name, is_bfloat16_supported(), torch)
    print(f"[merge] adapter={adapter_dir}")
    print(f"[merge] base={base}")
    print(f"[merge] dtype={dtype_name} -> {dtype} max_seq={max_seq}")
    print(f"[merge] out={out}")

    # Passing the adapter directory as `model_name` makes Unsloth read
    # adapter_config.json and load the matching base model first.
    model, tok = FastLanguageModel.from_pretrained(
        model_name=str(adapter_dir),
        max_seq_length=max_seq,
        dtype=dtype,
        load_in_4bit=False,          # merge in 16-bit, not 4-bit
        device_map={"": 0},
    )
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained_merged(str(out), tok, save_method="merged_16bit")
    tok.save_pretrained(str(out))
    (out / "merge_meta.json").write_text(json.dumps({
        "checkpoint": str(adapter_dir),
        "base_model": base,
        "max_seq": max_seq,
        "dtype": dtype_name,
        "resolved_dtype": str(dtype),
        "save_method": "merged_16bit",
    }, indent=2), encoding="utf-8")
    print(f"[merge] merged fp16 -> {out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--limit", type=int, default=0,
                    help="smoke test: only the first N rows (skips tokenizing the rest)")
    ap.add_argument("--resume", default=None)
    a = ap.parse_args(argv)
    cfg = load(a.config)
    if unsloth is None:
        raise SystemExit(f"[sft] {UNSLOTH_HINT}")

    import pandas as pd
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer
    from unsloth import is_bfloat16_supported
    from unsloth.chat_templates import train_on_responses_only

    from .config import build_sft_config, trainer_tokenizer_kw

    dtype_name = str(cfg.get("dtype", "auto"))
    bf16_ok = is_bfloat16_supported()
    dtype = resolve_dtype(dtype_name, bf16_ok, torch)
    print(f"[sft] dtype={dtype_name} -> {dtype} (bf16_supported={bf16_ok})")
    model, tok = build_model(cfg, dtype)

    # Fail in ~1 s instead of at the first optimizer step (~11 min on Kaggle).
    # fp32 embeddings are tolerated; a 16-bit mismatch is not.
    try:
        got = model.get_input_embeddings().weight.dtype
    except Exception:  # pragma: no cover - Unsloth build without embeddings accessor
        got = getattr(model.config, "torch_dtype", None)
    if got in (torch.float16, torch.bfloat16) and got != dtype:
        raise SystemExit(
            f"[sft] model loaded as {got}, trainer expects {dtype}; "
            "refusing to start (GradScaler cannot unscale bf16 grads)"
        )

    df = pd.read_parquet(cfg.data)
    if a.limit:
        df = df.head(a.limit).reset_index(drop=True)
    df["text"] = render_texts(df, tok)
    ds = Dataset.from_pandas(df[["text"]], preserve_index=False)
    prompt_format = cfg.get("prompt_format", "code")
    print(f"[sft] format={prompt_format} rows={len(df)} max_seq={cfg.max_seq} limit={a.limit or 'all'}")

    out = cfg.out
    max_steps = a.max_steps if a.max_steps != -1 else int(cfg.get("max_steps", -1))
    warmup_steps = warmup_for(max_steps)
    run_name = str(cfg.get("run_name") or Path(out).name)
    wandb_project = str(cfg.get("wandb_project", "group-project"))
    wandb_entity = str(cfg.get("wandb_entity", "comp4901b-project"))
    report_to = str(cfg.get("report_to", "wandb")).lower()
    checkpoint_upload = str(cfg.get("checkpoint_upload", "wandb")).lower()
    if report_to == "wandb" or checkpoint_upload == "wandb":
        # HF's WandbCallback reads this env var; setting it here makes the
        # project explicit instead of relying on the notebook environment.
        os.environ.setdefault("WANDB_PROJECT", wandb_project)
        os.environ.setdefault("WANDB_ENTITY", wandb_entity)
    args = build_sft_config(
        SFTConfig,
        cfg.max_seq,
        output_dir=out,
        run_name=run_name,
        dataset_text_field="text",
        per_device_train_batch_size=cfg.batch,
        gradient_accumulation_steps=cfg.grad_accum,
        num_train_epochs=cfg.epochs,
        max_steps=max_steps,
        learning_rate=cfg.lr,
        warmup_steps=warmup_steps,
        lr_scheduler_type="cosine",
        optim="paged_adamw_8bit",
        **amp_flags(dtype, torch),
        logging_steps=10,
        save_steps=cfg.save_steps,
        save_total_limit=2,
        seed=cfg.seed,
        report_to=("none" if report_to == "none" else report_to),
        remove_unused_columns=False,
    )
    # TRL 1.15/1.17 SFTConfig exposes `warmup_steps` but not `warmup_ratio`;
    # HF prefers `warmup_steps` when it is > 0.
    if warmup_steps > 0:
        args.warmup_steps = warmup_steps
        print(f"[sft] warmup_steps={warmup_steps} (3% of {max_steps})")
    else:
        args.warmup_ratio = 0.03
        print("[sft] no max_steps -> warmup_ratio=0.03")
    trainer = SFTTrainer(
        model=model,
        **trainer_tokenizer_kw(SFTTrainer, tok),
        train_dataset=ds,
        args=args,
    )
    # Only the assistant span contributes to the loss.
    trainer = train_on_responses_only(
        trainer,
        instruction_part="<|im_start|>user\n",
        response_part="<|im_start|>assistant\n",
    )
    try:
        kept = len(trainer.train_dataset)
        print(f"[sft] rows after response-only masking: {kept}/{len(ds)}")
        if kept == 0:
            raise SystemExit("[sft] every row was fully masked; check the chat template")
    except AttributeError:
        pass

    # Write train_meta.json *before* training: a 12 h kill used to leave no
    # record of max_seq/config, which forced `sft-merge` to guess.
    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "train_meta.json").write_text(json.dumps({
        "model": cfg.model,
        "data": cfg.data,
        "prompt_format": prompt_format,
        "max_seq": cfg.max_seq,
        "max_steps": max_steps,
        "warmup_steps": warmup_steps,
        "dtype": dtype_name,
        "resolved_dtype": str(dtype),
        "limit": a.limit,
        "rows": len(df),
        "run_name": run_name,
        "wandb_project": wandb_project,
        "wandb_entity": wandb_entity,
        "checkpoint_upload": checkpoint_upload,
        "checkpoint_upload_steps": upload_interval(cfg),
    }, indent=2))

    uploader = None
    if checkpoint_upload == "wandb":
        uploader = CheckpointUploader(
            project=wandb_project,
            entity=wandb_entity,
            run_name=run_name,
            interval=upload_interval(cfg),
            adapter_only=bool(cfg.get("checkpoint_adapter_only", False)),
        )
        trainer.add_callback(CheckpointCallback(uploader))
        print(f"[sft] checkpoint upload: wandb/{wandb_project} "
              f"every {uploader.interval} steps -> {run_name}-ckpt")
    try:
        trainer.train(resume_from_checkpoint=a.resume)
    finally:
        if uploader is not None:
            uploader.close()

    model.save_pretrained(f"{out}/adapter")
    tok.save_pretrained(f"{out}/adapter")
    if cfg.merge:
        model.save_pretrained_merged(f"{out}/merged", tok, save_method="merged_16bit")
        print(f"[sft] merged fp16 -> {out}/merged")
    print(f"[sft] adapter -> {out}/adapter")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
