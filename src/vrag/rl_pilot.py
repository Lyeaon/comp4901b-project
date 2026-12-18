"""RL pilot: does a learnable band exist before spending GPU hours on GRPO?

GRPO only produces a gradient when the rollouts for one prompt disagree. If all
N samples pass, or all N fail, the group advantage is zero and the update is
skipped. So before launching RL we draw N rollouts per task from the SFT policy
and keep only tasks with `1 <= passes <= N-1` (the *learnable band*).

This command implements the pilot decision the proposal calls for:
  * band size < --min-band  -> ABORT (not enough signal to train on)
  * every task has zero reward variance -> ABORT (reward still degenerate)

Usage:
    # score an existing rollouts file
    python -m vrag.rl_pilot report --rollouts runs/pilot/rollouts.jsonl --n 8

    # generate rollouts with the CoT SFT model (GPU / HF checkpoint)
    python -m vrag.rl_pilot generate --backend hf \
        --model runs/sft_cot/merged --split train --n 8 --limit 50 \
        --prompt-format cot

    # smoke the generator against LM Studio (base model -> expect all-zero)
    python -m vrag.rl_pilot generate --backend lmstudio --limit 3 --n 2

Rollouts are appended to JSONL, so a killed session resumes by re-running with
the same --out.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path

from .paths import GRPO_PARQUET, GRPO_VAL_PARQUET, RUNS

DEFAULT_OUT = RUNS / "rl_pilot" / "rollouts_cot.jsonl"


def load_tasks(path: Path, limit: int | None = None) -> list[dict]:
    import pandas as pd

    df = pd.read_parquet(path)
    if limit:
        df = df.head(limit)
    return [
        {
            "task_id": str(r.task_id),
            "spec": r.spec,
            "meta": json.loads(r.meta),
            "golden": r.golden,
        }
        for r in df.itertuples()
    ]


def _gen(backend: str, model: str, max_tokens: int, temperature: float):
    from .eval_verilogeval import HFGen, LMStudioGen

    if backend == "lmstudio":
        return LMStudioGen(model, max_tokens=max_tokens, temperature=temperature)
    return HFGen(model, max_new_tokens=max_tokens, temperature=temperature)


def generate(
    backend: str,
    model: str,
    split: str,
    n: int,
    limit: int | None,
    out: Path,
    max_tokens: int | None = None,
    temperature: float = 0.9,
    prompt_format: str = "cot",
) -> int:
    from .prompts import build_prompt_for_format
    from .reward import extract, score_detail

    if max_tokens is None:
        max_tokens = 12288 if prompt_format == "cot" else 512
    src = GRPO_PARQUET if split == "train" else GRPO_VAL_PARQUET
    tasks = load_tasks(src, limit)
    out.parent.mkdir(parents=True, exist_ok=True)

    done: set[tuple[str, int]] = set()
    seen_formats: set[str] = set()
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
                done.add((r["task_id"], r["sample"]))
                seen_formats.add(r.get("prompt_format", "code"))
            except (json.JSONDecodeError, KeyError):
                continue
        stale = seen_formats - {prompt_format}
        if stale:
            raise SystemExit(
                f"[pilot] {out} already holds {sorted(stale)} rollouts; "
                f"refusing to mix them with {prompt_format}. Use a new --out."
            )
        print(f"[pilot] resuming: {len(done)} rollouts already present")

    gen = _gen(backend, model, max_tokens, temperature)
    t0 = time.time()
    wrote = 0
    with open(out, "a", encoding="utf-8") as f:
        for ti, task in enumerate(tasks, 1):
            msgs = build_prompt_for_format(task["spec"], prompt_format)
            for s in range(n):
                if (task["task_id"], s) in done:
                    continue
                try:
                    text = gen(msgs)
                    err = None
                except Exception as e:  # keep the pilot alive
                    text, err = "", f"{type(e).__name__}: {e}"
                code = extract(text) if text else ""
                status, reward = score_detail(task["meta"], task["golden"], code)
                rec = {
                    "task_id": task["task_id"],
                    "sample": s,
                    "status": status,
                    "reward": reward,
                    "prompt_format": prompt_format,
                    "max_tokens": max_tokens,
                    "code": code,
                    "error": err,
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                wrote += 1
            print(
                f"[pilot] {ti}/{len(tasks)} task {task['task_id']} "
                f"({wrote} new rollouts, {time.time()-t0:.0f}s)",
                flush=True,
            )
    print(f"[pilot] wrote {wrote} rollouts -> {out}")
    return 0


def summarise(rollouts: Path, n_expected: int, min_band: int) -> dict:
    by_task: dict[str, list[float]] = defaultdict(list)
    statuses: dict[str, list[str]] = defaultdict(list)
    for line in rollouts.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        by_task[r["task_id"]].append(float(r["reward"]))
        statuses[r["task_id"]].append(r.get("status", "?"))

    rows = []
    for tid, rewards in by_task.items():
        n = len(rewards)
        passes = int(sum(1 for x in rewards if x >= 0.5))
        rows.append(
            {
                "task_id": tid,
                "n": n,
                "passes": passes,
                "mean": sum(rewards) / n,
                "std": statistics.pstdev(rewards) if n > 1 else 0.0,
                "statuses": statuses[tid],
            }
        )

    band = [r for r in rows if 0 < r["passes"] < r["n"]]
    all_fail = [r for r in rows if r["passes"] == 0]
    all_pass = [r for r in rows if r["passes"] == r["n"]]
    mean_std = statistics.mean([r["std"] for r in rows]) if rows else 0.0
    band_std = statistics.mean([r["std"] for r in band]) if band else 0.0

    reasons = []
    if len(band) < min_band:
        reasons.append(f"learnable band {len(band)} < min_band {min_band}")
    if band_std == 0.0:
        reasons.append("reward variance is zero inside the band")

    res = {
        "rollouts_file": str(rollouts),
        "tasks": len(rows),
        "rollouts": sum(r["n"] for r in rows),
        "n_expected_per_task": n_expected,
        "band": len(band),
        "band_fraction": (len(band) / len(rows)) if rows else 0.0,
        "all_fail": len(all_fail),
        "all_pass": len(all_pass),
        "mean_reward": (sum(r["mean"] for r in rows) / len(rows)) if rows else 0.0,
        "mean_reward_std": mean_std,
        "band_mean_std": band_std,
        "band_tasks": [r["task_id"] for r in band],
        "decision": "GO" if not reasons else "ABORT",
        "reasons": reasons,
        "per_task": rows,
    }
    return res


def print_summary(res: dict) -> None:
    print(f"[pilot] tasks={res['tasks']} rollouts={res['rollouts']} (n={res['n_expected_per_task']})")
    print(f"[pilot] mean reward={res['mean_reward']:.3f}  mean reward std={res['mean_reward_std']:.3f}")
    print(
        f"[pilot] band (1..n-1 passes)={res['band']} "
        f"({100*res['band_fraction']:.1f}%)  all_fail={res['all_fail']}  all_pass={res['all_pass']}"
    )
    print(f"[pilot] band mean std={res['band_mean_std']:.3f}")
    print(f"[pilot] DECISION: {res['decision']}")
    for r in res["reasons"]:
        print(f"[pilot]   abort reason: {r}")
    if res["band_tasks"]:
        print(f"[pilot] band tasks: {', '.join(res['band_tasks'][:20])}")


def report(rollouts: Path, n: int, min_band: int, out: Path | None) -> int:
    if not rollouts.exists():
        raise SystemExit(f"[pilot] no rollouts at {rollouts}")
    res = summarise(rollouts, n, min_band)
    print_summary(res)
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=2))
        print(f"[pilot] -> {out}")
    return 0 if res["decision"] == "GO" else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="GRPO learnable-band pilot")
    sub = ap.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="draw rollouts from a policy")
    g.add_argument("--backend", choices=["lmstudio", "hf"], default="hf")
    g.add_argument("--model", default="runs/sft_cot/merged")
    g.add_argument("--split", choices=["train", "val"], default="train")
    g.add_argument("--n", type=int, default=8)
    g.add_argument("--limit", type=int, default=50)
    g.add_argument("--max-tokens", type=int, default=None,
                   help="generation budget; default 12288 for cot, 512 for code")
    g.add_argument("--temperature", type=float, default=0.9)
    g.add_argument("--prompt-format", choices=["code", "cot"], default="cot")
    g.add_argument("--out", default=None,
                   help="rollouts jsonl (default runs/rl_pilot/rollouts_<format>.jsonl)")

    r = sub.add_parser("report", help="select the learnable band")
    r.add_argument("--rollouts", default=None,
                   help="default runs/rl_pilot/rollouts_cot.jsonl")
    r.add_argument("--n", type=int, default=8)
    r.add_argument("--min-band", type=int, default=30)
    r.add_argument("--out", default=str(RUNS / "rl_pilot" / "pilot.json"))

    a = ap.parse_args(argv)
    if a.cmd == "generate":
        out = Path(a.out) if a.out else (
            RUNS / "rl_pilot" / f"rollouts_{a.prompt_format}.jsonl"
        )
        return generate(
            a.backend, a.model, a.split, a.n, a.limit, out,
            a.max_tokens, a.temperature, a.prompt_format,
        )
    rollouts = Path(a.rollouts) if a.rollouts else (
        RUNS / "rl_pilot" / "rollouts_cot.jsonl"
    )
    return report(rollouts, a.n, a.min_band, Path(a.out))


if __name__ == "__main__":
    raise SystemExit(main())
