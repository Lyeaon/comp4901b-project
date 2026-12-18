"""Paired statistical analysis of the retrieval x fine-tuning design.

Input: one or more run directories produced by `vrag eval`, each containing
`predictions.jsonl` with one line per (problem_id, condition, status).

The analysis supports the proposal's base/SFT/GRPO comparison and legacy
debug/ablation run sets. The SFT arm is CoT SFT (a deviation from the proposal's
code-only SFT, see WORK.md §5.19); GRPO is conditional (E7/E8).

Design (proposal labels):

                       no context      retrieved context
    base model         E1 / none       E2 / rag
    SFT (CoT)          E4 / none       E5 / rag
    SFT + GRPO         E7 / none       E8 / rag

Random controls are E10 (base) and E11 (SFT). The proposal leaves random context
unevaluated for RL, so `sft_grpo` runs `none,rag` only.

Every comparison is **paired on task**: the same 155 VerilogEval problems are
used in every cell, so we resample task ids, never individual predictions.

Usage:
    python -m vrag.analysis base=runs/eval_base sft=runs/eval_sft
    python -m vrag.analysis base=... sft=... sft_rl=... --primary rag
    python -m vrag.analysis base=... sft=... --out runs/analysis

Outputs `analysis.json` and `analysis.md` (a paper-ready table) in --out.

Notes:
  * Prob099 is excluded by default: its shipped testbench instantiates ports
    Y2/Y4 that its own reference module lacks, so no model can pass it.
  * Categories are inferred from the spec text (clk/posedge => sequential).
    They are a heuristic, not the benchmark's official taxonomy.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
from collections import OrderedDict
from pathlib import Path

from .paths import RUNS, SPEC2RTL

INVALID_DEFAULT = {"Prob099"}
SEQ_RE = re.compile(r"\b(clk|clock|posedge|negedge)\b", re.I)


# --------------------------------------------------------------------------- #
# loading
# --------------------------------------------------------------------------- #
def parse_run_specs(specs: list[str]) -> "OrderedDict[str, Path]":
    """Accept `label=dir` or a bare directory (label = directory stem)."""
    out: OrderedDict[str, Path] = OrderedDict()
    for s in specs:
        if "=" in s:
            label, path = s.split("=", 1)
        else:
            path = s
            label = Path(s).name
        p = Path(path)
        if not (p / "predictions.jsonl").exists():
            raise SystemExit(f"[analysis] {p} has no predictions.jsonl")
        out[label] = p
    return out


def load_predictions(run_dir: Path) -> dict[str, dict[str, str]]:
    """{condition: {problem_id: status}}"""
    out: dict[str, dict[str, str]] = {}
    with open(run_dir / "predictions.jsonl", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            out.setdefault(r["condition"], {})[r["problem_id"]] = r["status"]
    return out


def load_diagnostics(run_dir: Path) -> dict[str, dict]:
    """Per-condition truncation / reasoning-token summaries for a run."""
    out: dict[str, dict] = {}
    with open(run_dir / "predictions.jsonl", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            d = out.setdefault(
                r["condition"],
                {"n": 0, "truncated": 0, "no_code": 0, "has_answer": 0,
                 "reasoning_tokens": 0, "answer_tokens": 0},
            )
            d["n"] += 1
            d["truncated"] += int(r.get("truncated", False))
            d["no_code"] += int(r.get("status") == "no_code")
            d["has_answer"] += int(r.get("has_answer", False))
            d["reasoning_tokens"] += int(r.get("reasoning_tokens", 0))
            d["answer_tokens"] += int(r.get("answer_tokens", 0))
    for d in out.values():
        n = d["n"] or 1
        d["truncated_rate"] = d["truncated"] / n
        d["no_code_rate"] = d["no_code"] / n
        d["has_answer_rate"] = d["has_answer"] / n
        d["reasoning_tokens_mean"] = d["reasoning_tokens"] / n
        d["answer_tokens_mean"] = d["answer_tokens"] / n
    return out


def load_categories() -> dict[str, str]:
    cats = {}
    for p in sorted(SPEC2RTL.glob("*_prompt.txt")):
        pid = p.name.split("_")[0]
        text = p.read_text(encoding="utf-8", errors="ignore")
        cats[pid] = "sequential" if SEQ_RE.search(text) else "combinational"
    return cats


# --------------------------------------------------------------------------- #
# statistics
# --------------------------------------------------------------------------- #
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def _common(*maps: dict[str, bool]) -> list[str]:
    ids = set(maps[0])
    for m in maps[1:]:
        ids &= set(m)
    return sorted(ids)


def paired_bootstrap(
    a: dict[str, bool],
    b: dict[str, bool],
    n_boot: int = 10_000,
    seed: int = 0,
) -> dict:
    """Bootstrap the paired difference mean(a) - mean(b) over tasks.

    `a` and `b` map problem_id -> passed. Resampling tasks (not predictions)
    preserves the pairing, which is what makes a 155-task benchmark usable.
    """
    ids = _common(a, b)
    n = len(ids)
    if n == 0:
        return {"n": 0, "delta": 0.0, "lo": 0.0, "hi": 0.0, "p_two_sided": 1.0}

    diffs = [int(a[i]) - int(b[i]) for i in ids]
    point = sum(diffs) / n

    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        s = 0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        boots.append(s / n)
    boots.sort()
    lo = boots[int(0.025 * n_boot)]
    hi = boots[int(0.975 * n_boot) - 1]

    # two-sided bootstrap p: fraction of resamples on the other side of 0
    if point >= 0:
        p = 2 * sum(1 for x in boots if x <= 0) / n_boot
    else:
        p = 2 * sum(1 for x in boots if x >= 0) / n_boot
    p = min(1.0, p)
    return {"n": n, "delta": point, "lo": lo, "hi": hi, "p_two_sided": p}


def mcnemar_exact(a: dict[str, bool], b: dict[str, bool]) -> dict:
    """Exact two-sided McNemar test for paired pass/fail (a vs b)."""
    ids = _common(a, b)
    b01 = sum(1 for i in ids if not a[i] and b[i])  # a fail, b pass
    b10 = sum(1 for i in ids if a[i] and not b[i])  # a pass, b fail
    n = b01 + b10
    if n == 0:
        return {"n_pairs": 0, "b01": 0, "b10": 0, "p_exact": 1.0}
    k = min(b01, b10)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return {
        "n_pairs": n,
        "b01": b01,
        "b10": b10,
        "p_exact": min(1.0, 2 * tail),
    }


def mde(a: dict[str, bool], b: dict[str, bool], power_z: float = 2.8) -> float:
    """Approximate minimum detectable paired difference at 80% power, a=0.05."""
    ids = _common(a, b)
    n = len(ids)
    if n == 0:
        return 0.0
    discordant = sum(1 for i in ids if a[i] != b[i])
    se = math.sqrt(max(discordant, 1) / (n * n))
    return power_z * se


# --------------------------------------------------------------------------- #
# reporting
# --------------------------------------------------------------------------- #
def rate(pred: dict[str, str], ids: list[str]) -> tuple[int, int]:
    k = sum(1 for i in ids if pred.get(i) == "pass")
    return k, len(ids)


def fmt_pct(k: int, n: int) -> str:
    if n == 0:
        return "—"
    return f"{100 * k / n:.1f}%"


def analyse(
    runs: "OrderedDict[str, dict[str, dict[str, str]]]",
    exclude: set[str],
    primary_condition: str,
    n_boot: int,
    seed: int,
) -> dict:
    cats = load_categories()

    # universe = tasks present in every run/condition, minus known-broken tasks
    all_ids = None
    for conds in runs.values():
        for pred in conds.values():
            ids = set(pred) - exclude
            all_ids = ids if all_ids is None else (all_ids & ids)
    ids = sorted(all_ids or [])
    # keep only tasks we can categorise (i.e. real VerilogEval problems)
    ids = [i for i in ids if i in cats]

    cells = OrderedDict()
    for label, conds in runs.items():
        for cond, pred in conds.items():
            k, n = rate(pred, ids)
            lo, hi = wilson(k, n)
            cells[f"{label}/{cond}"] = {
                "run": label,
                "condition": cond,
                "n": n,
                "pass": k,
                "pass@1": (k / n) if n else 0.0,
                "ci95": [lo, hi],
            }

    bools = {
        (label, cond): {i: pred.get(i) == "pass" for i in ids}
        for label, conds in runs.items()
        for cond, pred in conds.items()
    }

    comparisons = []

    def add(name: str, a_key: tuple, b_key: tuple, kind: str):
        if a_key not in bools or b_key not in bools:
            return
        a, b = bools[a_key], bools[b_key]
        bt = paired_bootstrap(a, b, n_boot, seed)
        mc = mcnemar_exact(a, b)
        comparisons.append(
            {
                "name": name,
                "kind": kind,
                "a": f"{a_key[0]}/{a_key[1]}",
                "b": f"{b_key[0]}/{b_key[1]}",
                "delta": bt["delta"],
                "ci95": [bt["lo"], bt["hi"]],
                "p_bootstrap": bt["p_two_sided"],
                "p_mcnemar": mc["p_exact"],
                "b01": mc["b01"],
                "b10": mc["b10"],
                "mde": mde(a, b),
            }
        )

    labels = list(runs)
    base = labels[0]
    # 1. compare each fine-tuned arm with the base wherever both have results.
    for cond in ("none", primary_condition, "random"):
        for label in labels[1:]:
            add(
                f"train:{label}-{base} @ {cond}",
                (label, cond),
                (base, cond),
                "training",
            )
        # Compare CoT SFT with code-only SFT only in legacy runs; the planned
        # CoT GRPO arm should instead be paired against its CoT SFT base.
        contrasts = (
            ("format:sft_cot-sft", "sft_cot", "sft", "format"),
            ("rl:sft_grpo-sft_cot", "sft_grpo", "sft_cot", "rl"),
            ("rl:sft_rl-sft", "sft_rl", "sft", "rl"),
        )
        for name, tuned, reference, kind in contrasts:
            if tuned in runs and reference in runs:
                add(
                    f"{name} @ {cond}",
                    (tuned, cond),
                    (reference, cond),
                    kind,
                )
    # 3. retrieval effect within each model (base and each fine-tune)
    for label in labels:
        add(
            f"rag-base @ {label}",
            (label, primary_condition),
            (label, "none"),
            "retrieval",
        )
        add(
            f"random-control @ {label}",
            (label, "random"),
            (label, "none"),
            "control",
        )
    # 4. interaction: does retrieval help more (or less) after fine-tuning?
    if len(labels) >= 2 and primary_condition in runs[base]:
        tuned = "sft_cot" if "sft_cot" in runs else (
            "sft" if "sft" in runs else labels[-1]
        )
        if "none" in runs[base] and "none" in runs[tuned]:
            # per-task interaction, then bootstrap
            i_ids = _common(bools[(base, "none")], bools[(base, primary_condition)],
                            bools[(tuned, "none")], bools[(tuned, primary_condition)])
            inter = [
                (int(bools[(tuned, primary_condition)][i]) - int(bools[(tuned, "none")][i]))
                - (int(bools[(base, primary_condition)][i]) - int(bools[(base, "none")][i]))
                for i in i_ids
            ]
            point = sum(inter) / len(inter) if inter else 0.0
            rng = random.Random(seed)
            boots = []
            for _ in range(n_boot):
                s = 0
                for _ in range(len(inter)):
                    s += inter[rng.randrange(len(inter))]
                boots.append(s / len(inter))
            boots.sort()
            comparisons.append(
                {
                    "name": f"interaction: {primary_condition} x ({tuned}-{base})",
                    "kind": "interaction",
                    "a": f"{tuned}/{primary_condition} - {tuned}/none",
                    "b": f"{base}/{primary_condition} - {base}/none",
                    "delta": point,
                    "ci95": [boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot) - 1]],
                    "p_bootstrap": None,
                    "p_mcnemar": None,
                    "b01": None,
                    "b10": None,
                    "mde": mde(bools[(base, "none")], bools[(base, primary_condition)]),
                }
            )

    # 4. per-category breakdown of the primary retrieval comparison
    categories = {}
    for label in labels:
        if primary_condition not in runs[label] or "none" not in runs[label]:
            continue
        for cat in ("sequential", "combinational"):
            sub = [i for i in ids if cats.get(i) == cat]
            if not sub:
                continue
            kn, _ = rate(runs[label]["none"], sub)
            kr, _ = rate(runs[label][primary_condition], sub)
            categories[f"{label}/{cat}"] = {
                "n": len(sub),
                "none": kn / len(sub),
                "rag": kr / len(sub),
                "delta": (kr - kn) / len(sub),
            }

    return {
        "n_tasks": len(ids),
        "excluded": sorted(exclude),
        "primary_condition": primary_condition,
        "runs": list(labels),
        "cells": cells,
        "comparisons": comparisons,
        "categories": categories,
        "method": {
            "bootstrap": f"{n_boot} paired task resamples, percentile CI",
            "mcnemar": "exact two-sided binomial",
            "mde": "2.8 * sqrt(discordant)/n, 80% power, alpha=0.05",
            "categories": "heuristic: spec mentions clk/clock/posedge/negedge",
        },
    }


def to_markdown(res: dict) -> str:
    lines = []
    lines.append(f"# Analysis ({res['n_tasks']} tasks, primary context = `{res['primary_condition']}`)\n")
    lines.append(f"Excluded: {', '.join(res['excluded']) or 'none'}\n")

    lines.append("## Pass@1 by cell\n")
    lines.append("| run | condition | n | pass | pass@1 | 95% CI |")
    lines.append("|---|---|---|---|---|---|")
    for c in res["cells"].values():
        lo, hi = c["ci95"]
        lines.append(
            f"| {c['run']} | {c['condition']} | {c['n']} | {c['pass']} | "
            f"{fmt_pct(c['pass'], c['n'])} | [{100*lo:.1f}, {100*hi:.1f}] |"
        )

    lines.append("\n## Comparisons (paired on task)\n")
    lines.append("| comparison | Δ (pp) | 95% CI (pp) | p (bootstrap) | p (McNemar) | MDE (pp) |")
    lines.append("|---|---|---|---|---|---|")
    for c in res["comparisons"]:
        lo, hi = c["ci95"]
        pb = "—" if c["p_bootstrap"] is None else f"{c['p_bootstrap']:.4f}"
        pm = "—" if c["p_mcnemar"] is None else f"{c['p_mcnemar']:.4f}"
        lines.append(
            f"| {c['name']} | {100*c['delta']:+.1f} | "
            f"[{100*lo:+.1f}, {100*hi:+.1f}] | {pb} | {pm} | {100*c['mde']:.1f} |"
        )

    if res["categories"]:
        lines.append("\n## Per-category (heuristic)\n")
        lines.append("| run/category | n | none | rag | Δ (pp) |")
        lines.append("|---|---|---|---|---|")
        for k, v in res["categories"].items():
            lines.append(
                f"| {k} | {v['n']} | {100*v['none']:.1f}% | {100*v['rag']:.1f}% | "
                f"{100*v['delta']:+.1f} |"
            )

    if res.get("diagnostics"):
        lines.append("\n## Generation diagnostics\n")
        lines.append(
            "| run | condition | n | truncated | no_code | has_answer | "
            "reasoning tok (mean) | answer tok (mean) |"
        )
        lines.append("|---|---|---|---|---|---|---|---|")
        for label, conds in res["diagnostics"].items():
            for cond, d in conds.items():
                lines.append(
                    f"| {label} | {cond} | {d['n']} | "
                    f"{100*d['truncated_rate']:.1f}% | {100*d['no_code_rate']:.1f}% | "
                    f"{100*d['has_answer_rate']:.1f}% | "
                    f"{d['reasoning_tokens_mean']:.0f} | {d['answer_tokens_mean']:.0f} |"
                )

    lines.append("\n## Method\n")
    for k, v in res["method"].items():
        lines.append(f"- **{k}**: {v}")
    return "\n".join(lines) + "\n"


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def log_analysis(
    res: dict,
    out: Path,
    project: str = "group-project",
    entity: str | None = "comp4901b-project",
) -> None:
    """Optional `analysis-main` W&B run: cells, paired deltas + result files."""
    try:
        import wandb
    except ModuleNotFoundError:
        print("[analysis] wandb not installed; skipping W&B logging")
        return
    try:
        run = wandb.init(
            project=project,
            entity=entity,
            name="analysis-main",
            job_type="analysis",
            reinit="finish_previous",
            dir=str(out),
            config={
                "n_tasks": res.get("n_tasks"),
                "runs": res.get("runs"),
                "primary_condition": res.get("primary_condition"),
                "excluded": res.get("excluded"),
            },
        )
        try:
            metrics: dict[str, float] = {}
            for key, cell in (res.get("cells") or {}).items():
                metrics[f"cell/{_slug(key)}/pass@1"] = cell["pass@1"]
            for c in res.get("comparisons") or []:
                slug = _slug(c["name"])
                metrics[f"delta/{slug}"] = c["delta"]
                if c.get("p_bootstrap") is not None:
                    metrics[f"p_bootstrap/{slug}"] = c["p_bootstrap"]
                if c.get("p_mcnemar") is not None:
                    metrics[f"p_mcnemar/{slug}"] = c["p_mcnemar"]
            run.log(metrics)
            run.summary.update(metrics)

            art = wandb.Artifact(
                name="analysis-main",
                type="analysis",
                description=f"paired analysis over {len(res.get('runs') or [])} runs",
            )
            for name in ("analysis.json", "analysis.md"):
                f = out / name
                if f.is_file():
                    art.add_file(str(f), name=name)
            run.log_artifact(art).wait()
        finally:
            run.finish()
        print(f"[analysis] logged analysis-main -> {project}")
    except Exception as e:  # logging must never invalidate the statistics
        print(f"[analysis] WARNING: W&B logging failed: {type(e).__name__}: {e}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="paired analysis of eval runs")
    ap.add_argument("runs", nargs="+", help="label=run_dir (first label is the base model)")
    ap.add_argument("--primary", default="rag", help="primary retrieval condition")
    ap.add_argument("--exclude", default=",".join(sorted(INVALID_DEFAULT)))
    ap.add_argument("--n-boot", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--wandb", action="store_true",
                    help="also log an `analysis-main` W&B run")
    ap.add_argument("--wandb-project", default="group-project")
    ap.add_argument("--wandb-entity", default="comp4901b-project")
    a = ap.parse_args(argv)

    specs = parse_run_specs(a.runs)
    runs = OrderedDict((label, load_predictions(p)) for label, p in specs.items())
    exclude = {x.strip() for x in a.exclude.split(",") if x.strip()}

    res = analyse(runs, exclude, a.primary, a.n_boot, a.seed)
    res["diagnostics"] = {label: load_diagnostics(p) for label, p in specs.items()}

    out = Path(a.out) if a.out else (next(iter(specs.values())) / "analysis")
    out.mkdir(parents=True, exist_ok=True)
    (out / "analysis.json").write_text(json.dumps(res, indent=2))
    md = to_markdown(res)
    (out / "analysis.md").write_text(md)
    print(md)
    print(f"[analysis] -> {out}")
    if a.wandb:
        log_analysis(res, out, project=a.wandb_project, entity=a.wandb_entity)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
