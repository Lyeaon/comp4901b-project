"""Local (Apple Silicon / CPU) smoke tests.

These validate the *plumbing*, not the science:
  doctor       environment + iverilog + LM Studio reachability
  reward-gate  prove the differential testbench accepts golden and rejects mutants
  probe        end-to-end VerilogEval run against LM Studio (prompt -> code -> iverilog)
  reward-check generate with LM Studio, score with the real reward function
  sft          manual LoRA loop on MPS/CPU (prompt-masked loss), a few steps
  grpo         best-effort tiny TRL GRPO run (may not work on MPS; see WORK.md)

Run from the repo root:
    python -m vrag.local_smoke doctor
"""
from __future__ import annotations

import argparse
import json
import time
from itertools import cycle
from pathlib import Path

from .paths import GRPO_PARQUET, RL_TRAIN, SFT_PARQUET, iverilog_version


def doctor() -> int:
    print(f"iverilog: {iverilog_version()}")
    print(f"sft parquet: {SFT_PARQUET.exists()} ({SFT_PARQUET})")
    print(f"grpo parquet: {GRPO_PARQUET.exists()} ({GRPO_PARQUET})")
    try:
        import torch

        print(f"torch: {torch.__version__}  mps={torch.backends.mps.is_available()}")
    except Exception as e:
        print(f"torch: unavailable ({e})")
    try:
        from openai import OpenAI

        cli = OpenAI(base_url="http://localhost:1234/v1", api_key="lm-studio")
        ids = [m.id for m in cli.models.list().data]
        print(f"lmstudio: {len(ids)} models -> {ids}")
    except Exception as e:
        print(f"lmstudio: unreachable ({e})")
    return 0


def reward_gate(limit: int = 20, workers: int = 8, split: str = "train") -> int:
    """Golden must pass, mutant must fail. This is the gate before any RL."""
    from .data.grpo_prep import build, load_tasks
    from .paths import RL_VAL

    src = RL_TRAIN if split == "train" else RL_VAL
    tasks = load_tasks(src, limit)
    print(f"[gate] {len(tasks)} tasks")
    df = build(src, GRPO_PARQUET, limit=limit, workers=workers)
    ok = len(df)
    print(f"[gate] RESULT kept={ok}/{len(tasks)}")
    if ok < len(tasks) * 0.8:
        print("[gate] WARNING: more than 20% of tasks failed the gate; inspect reasons above")
    return 0 if ok else 1


def probe(limit: int = 3, conditions: str = "none,rag,random", model: str = "qwen2.5-coder-1.5b-instruct-mlx") -> int:
    from .eval_verilogeval import LMStudioGen, evaluate

    gen = LMStudioGen(model, max_tokens=768)
    evaluate(
        gen,
        conditions=tuple(conditions.split(",")),
        limit=limit,
        model_name=model,
    )
    return 0


def reward_check(limit: int = 2, n: int = 4, model: str = "qwen2.5-coder-1.5b-instruct-mlx") -> int:
    """Generate real completions with LM Studio and score them."""
    import pandas as pd
    from openai import OpenAI

    from .prompts import build_prompt
    from .reward import score_one

    df = pd.read_parquet(GRPO_PARQUET).head(limit)
    cli = OpenAI(base_url="http://localhost:1234/v1", api_key="lm-studio")

    all_scores = []
    for r in df.itertuples():
        meta = json.loads(r.meta)
        msgs = build_prompt(r.spec)
        scores = []
        for _ in range(n):
            resp = cli.chat.completions.create(
                model=model, messages=msgs, temperature=0.9, top_p=0.95, max_tokens=512
            )
            text = resp.choices[0].message.content or ""
            from .reward import extract

            s = score_one(meta, r.golden, extract(text), shaped=False)
            scores.append(s)
            print(f"  task {r.task_id} reward={s}")
        all_scores += scores
        print(f"[reward-check] task {r.task_id} mean={sum(scores)/len(scores):.2f}")

    if all_scores:
        print(
            f"[reward-check] overall mean={sum(all_scores)/len(all_scores):.3f} "
            f"nonzero={sum(1 for s in all_scores if s > 0)}/{len(all_scores)}"
        )
        print("[reward-check] all-zero is expected for a base model; that is why the gate matters")
    return 0


def sft(
    model_name: str = "Qwen/Qwen2.5-Coder-0.5B-Instruct",
    n: int = 32,
    max_steps: int = 10,
    max_len: int = 512,
    lr: float = 2e-4,
    dtype: str = "float32",
) -> int:
    """Manual LoRA loop: explicit prompt masking, no Trainer, no Unsloth."""
    import pandas as pd
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from .prompts import as_messages

    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    torch_dtype = torch.float16 if dtype == "float16" else torch.float32
    print(f"[sft] device={dev} dtype={dtype} model={model_name}")

    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch_dtype, attn_implementation="sdpa"
    ).to(dev)
    model = get_peft_model(
        model,
        LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0,
                   target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"),
    )
    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)

    df = pd.read_parquet(SFT_PARQUET).head(n)
    rows = list(df.itertuples())
    t0 = time.time()

    for step in range(max_steps):
        row = rows[step % len(rows)]
        msgs = as_messages(row.messages)
        prompt_ids = tok.apply_chat_template(msgs[:-1], tokenize=True, add_generation_prompt=True, return_dict=False)
        full_ids = tok.apply_chat_template(msgs, tokenize=True, return_dict=False)
        full_ids = full_ids[:max_len]
        labels = [-100] * min(len(prompt_ids), len(full_ids)) + full_ids[len(prompt_ids):]
        labels = labels[: len(full_ids)]
        if len(full_ids) <= len(prompt_ids) or len(full_ids) < 8:
            continue
        ids = torch.tensor([full_ids], device=dev)
        lab = torch.tensor([labels], device=dev)
        out = model(input_ids=ids, labels=lab)
        out.loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        print(f"[sft] step {step + 1}/{max_steps} loss={out.loss.item():.4f} seq={len(full_ids)}")

    print(f"[sft] done in {time.time() - t0:.1f}s (smoke test only, not a real run)")
    return 0


def grpo(
    model_name: str = "Qwen/Qwen2.5-Coder-0.5B-Instruct",
    n: int = 2,
    num_generations: int = 2,
    max_completion: int = 96,
    max_steps: int = 1,
) -> int:
    """Legacy code-format plumbing smoke; not the proposal CoT GRPO training path."""
    import pandas as pd
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer

    from .config import build_config
    from .prompts import build_prompt
    from .reward import make_reward

    df = pd.read_parquet(GRPO_PARQUET).head(n)
    ds = Dataset.from_pandas(df[["task_id", "spec", "meta", "golden"]], preserve_index=False)
    ds = ds.map(lambda r: {"prompt": build_prompt(r["spec"])})
    meta_by_id = {
        r["task_id"]: {"meta": json.loads(r["meta"]), "golden": r["golden"]}
        for r in df.to_dict("records")
    }
    trainer = GRPOTrainer(
        model=model_name,
        reward_funcs=[make_reward(meta_by_id, workers=2)],
        train_dataset=ds,
        args=build_config(
            GRPOConfig,
            output_dir="runs/grpo_local",
            per_device_train_batch_size=num_generations,
            num_generations=num_generations,
            max_completion_length=max_completion,
            max_steps=max_steps,
            learning_rate=1e-5,
            logging_steps=1,
            report_to="none",
            remove_unused_columns=False,
            use_cpu=not __import__("torch").backends.mps.is_available(),
        ),
    )
    trainer.train()
    print("[grpo] finished (smoke test)")
    return 0


TASKS = {
    "doctor": doctor,
    "reward-gate": reward_gate,
    "probe": probe,
    "reward-check": reward_check,
    "sft": sft,
    "grpo": grpo,
}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=sorted(TASKS))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--max-steps", type=int, default=None)
    a = ap.parse_args(argv)

    kw = {}
    if a.limit is not None:
        kw["limit"] = a.limit
    if a.model:
        kw["model"] = a.model
    if a.n is not None:
        kw["n"] = a.n
    if a.max_steps is not None:
        kw["max_steps"] = a.max_steps
    return TASKS[a.task](**kw)


if __name__ == "__main__":
    raise SystemExit(main())
