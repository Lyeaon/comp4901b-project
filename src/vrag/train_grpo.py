"""CoT GRPO from the merged CoT SFT model, with a functional reward.

This is the conditional experiment: it only runs if the reward gate passes and
a pilot shows non-degenerate reward variation. See WORK.md.

Usage (Kaggle CUDA; a short Unsloth MLX smoke also runs on Apple Silicon):
    python -m vrag.cli grpo --config configs/grpo_kaggle.yaml
"""
from __future__ import annotations

# Unsloth patches transformers/trl/torch on import; keep this before every other
# third-party import (same rule as train_sft.py). The float32 escape hatch stays
# commented out: the real fix is the explicit dtype + amp flags below.
# import os
# os.environ["UNSLOTH_FORCE_FLOAT32"] = "1"
try:
    import unsloth  # noqa: F401  (imported for its side effects)
except ModuleNotFoundError as _e:
    if _e.name != "unsloth":
        raise
    unsloth = None  # type: ignore[assignment]

import argparse
import json
import os
from pathlib import Path

from .checkpoint import CheckpointCallback, CheckpointUploader, upload_interval
from .config import load
from .prompts import build_prompt_for_format, system_for
from .reward import make_reward

UNSLOTH_HINT = (
    "unsloth is not installed; install the Kaggle GPU stack with "
    "`bash scripts/kaggle_setup.sh`, or install Unsloth's MLX extras on Apple Silicon."
)

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--resume", default=None)
    a = ap.parse_args(argv)
    cfg = load(a.config)
    if unsloth is None:
        raise SystemExit(UNSLOTH_HINT)
    prompt_format = cfg.get("prompt_format")
    if not isinstance(prompt_format, str):
        raise SystemExit(
            "[grpo] config must declare prompt_format ('cot' for the proposal arm; "
            "'code' is only for an explicitly documented ablation)."
        )
    system_for(prompt_format)

    import pandas as pd
    import torch
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer
    from unsloth import FastLanguageModel, is_bfloat16_supported

    from .config import build_grpo_config, trainer_tokenizer_kw
    from .train_sft import amp_flags, resolve_dtype

    dtype_name = str(cfg.get("dtype", "auto"))
    dtype = resolve_dtype(dtype_name, is_bfloat16_supported(), torch)
    backend = getattr(unsloth, "DEVICE_TYPE", "cuda")
    is_mlx = backend == "mlx"
    if is_mlx and dtype is torch.bfloat16 and not is_bfloat16_supported():
        raise SystemExit("[grpo] this Apple Silicon MLX runtime requires float16, not bfloat16.")
    model_dtype = ("float16" if dtype is torch.float16 else "bfloat16") if is_mlx else dtype
    use_vllm = bool(cfg.use_vllm)
    if is_mlx and use_vllm:
        print("[grpo] MLX uses native sampling; disabling the CUDA-only vLLM path.")
        use_vllm = False
    amp = {} if is_mlx else amp_flags(dtype, torch)
    optimizer = "adamw" if is_mlx else "paged_adamw_8bit"
    print(
        f"[grpo] backend={backend} dtype={dtype_name} -> {model_dtype} "
        f"(bf16_supported={is_bfloat16_supported()})"
    )

    df = pd.read_parquet(cfg.data)
    ds = Dataset.from_pandas(df[["task_id", "spec", "meta", "golden"]], preserve_index=False)
    ds = ds.map(lambda r: {"prompt": build_prompt_for_format(r["spec"], prompt_format)})
    print(f"[grpo] prompts={len(ds)}")

    meta_by_id = {
        r["task_id"]: {"meta": json.loads(r["meta"]), "golden": r["golden"]}
        for r in df.to_dict("records")
    }

    model, tok = FastLanguageModel.from_pretrained(
        model_name=cfg.sft_model,
        max_seq_length=cfg.max_seq,
        dtype=model_dtype,
        load_in_4bit=True,
        fast_inference=use_vllm,
        max_lora_rank=cfg.lora_r,
        gpu_memory_utilization=cfg.gpu_mem_util,
        device_map={"": 0},
        use_gradient_checkpointing=True,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=0.0,
        bias="none",
        target_modules=TARGETS,
        random_state=cfg.seed,
        max_seq_length=cfg.max_seq,
    )

    run_name = str(cfg.get("run_name") or Path(cfg.out).name)
    wandb_project = str(cfg.get("wandb_project", "group-project"))
    wandb_entity = str(cfg.get("wandb_entity", "comp4901b-project"))
    report_to = str(cfg.get("report_to", "wandb")).lower()
    checkpoint_upload = str(cfg.get("checkpoint_upload", "wandb")).lower()
    if report_to == "wandb" or checkpoint_upload == "wandb":
        os.environ.setdefault("WANDB_PROJECT", wandb_project)
        os.environ.setdefault("WANDB_ENTITY", wandb_entity)
    max_steps = a.max_steps if a.max_steps is not None else cfg.max_steps

    trainer = GRPOTrainer(
        model=model,
        **trainer_tokenizer_kw(GRPOTrainer, tok),
        train_dataset=ds,
        reward_funcs=[make_reward(meta_by_id, workers=cfg.reward_workers, shaped=cfg.shaped_reward)],
        args=build_grpo_config(
            GRPOConfig,
            None if is_mlx else GRPOTrainer,
            output_dir=cfg.out,
            learning_rate=cfg.lr,
            beta=cfg.beta,  # 0.0 drops the reference model entirely
            num_generations=cfg.num_generations,
            max_seq_length=cfg.max_seq,
            max_prompt_length=cfg.max_prompt_len,
            max_completion_length=cfg.max_completion_len,
            temperature=cfg.temperature,
            epsilon=0.2,
            loss_type="grpo",
            per_device_train_batch_size=cfg.batch,
            gradient_accumulation_steps=cfg.grad_accum,
            use_vllm=use_vllm,
            vllm_gpu_memory_utilization=cfg.gpu_mem_util,
            **amp,
            optim=optimizer,
            logging_steps=1,
            save_steps=cfg.save_steps,
            save_total_limit=2,
            max_steps=max_steps,
            seed=cfg.seed,
            run_name=run_name,
            report_to=("none" if report_to == "none" else report_to),
            # Required: otherwise task_id/meta/golden never reach the reward fn
            # and every reward is 0.
            remove_unused_columns=False,
        ),
    )

    out_dir = Path(cfg.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "train_meta.json").write_text(json.dumps({
        "model": cfg.sft_model,
        "data": cfg.data,
        "prompt_format": prompt_format,
        "backend": backend,
        "max_seq": cfg.max_seq,
        "max_steps": max_steps,
        "dtype": dtype_name,
        "resolved_dtype": str(model_dtype),
        "use_vllm": use_vllm,
        "rows": len(ds),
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
        print(f"[grpo] checkpoint upload: wandb/{wandb_project} "
              f"every {uploader.interval} steps -> {run_name}-ckpt")
    try:
        trainer.train(resume_from_checkpoint=a.resume)
    finally:
        if uploader is not None:
            uploader.close()
    model.save_pretrained(f"{cfg.out}/adapter")
    tok.save_pretrained(f"{cfg.out}/adapter")
    if cfg.get("merge", False):
        # The RL arm is evaluated as a standalone model, so save a merged fp16
        # checkpoint: stacking two PEFT adapters at eval time is error-prone.
        model.save_pretrained_merged(f"{cfg.out}/merged", tok, save_method="merged_16bit")
        print(f"[grpo] merged fp16 -> {cfg.out}/merged")
    print(f"[grpo] adapter -> {cfg.out}/adapter")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
