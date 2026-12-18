"""Run the full evaluation matrix and hand the result to the paired analysis.

This evaluates each configured model on the same problems and conditions,
writes one run directory per model, then calls `analysis.py` on all of them.
The default config contains proposal-level base, CoT SFT, and a planned CoT
SFT+GRPO model. GRPO evaluation cannot run until its training checkpoint exists.

    python -m vrag.eval_matrix --config configs/eval_matrix.yaml
    python -m vrag.eval_matrix --config configs/eval_matrix.yaml --only base,sft_cot
    python -m vrag.eval_matrix --config configs/eval_matrix.yaml --only sft_grpo

Cross-session resume: `predictions.jsonl` is uploaded to W&B Artifacts while the
evaluation runs (`eval-<label>-preds`, aliases `latest`/`step-<n>`/`final`), and
pulled back at the start of the next session. A CoT arm that hits the 12 h cap
therefore loses at most `progress_every` predictions, not the whole run. A
complete local run is skipped without touching the network; `--no-wandb-resume`
disables the pull, and `--force` discards it.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from . import eval_artifacts as ea
from .config import load
from .paths import ROOT, RUNS


def _make_gen(entry: dict, max_tokens: int):
    backend = entry.get("backend", "hf")
    if backend == "lmstudio":
        from .eval_verilogeval import LMStudioGen

        return LMStudioGen(
            entry["model"],
            base_url=entry.get("base_url", "http://localhost:1234/v1"),
            max_tokens=max_tokens,
        )
    from .eval_verilogeval import HFGen

    return HFGen(
        entry["model"],
        adapter=entry.get("adapter"),
        max_new_tokens=max_tokens,
        device=entry.get("device", "auto"),
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="run the full eval matrix")
    ap.add_argument("--config", default=str(ROOT / "configs" / "eval_matrix.yaml"))
    ap.add_argument("--only", default=None, help="comma-separated model labels")
    ap.add_argument("--no-analyze", action="store_true")
    ap.add_argument("--force", action="store_true", help="re-run even if complete")
    ap.add_argument("--progress-every", type=int, default=None,
                    help="upload a prediction snapshot every N rows "
                         "(default: config, then 25)")
    ap.add_argument("--no-wandb-resume", action="store_true",
                    help="do not pull eval-<label>-preds:latest before evaluating")
    a = ap.parse_args(argv)

    cfg = load(a.config)
    conditions = tuple(cfg.get("conditions") or ["none", "rag", "random"])
    limit = int(cfg.get("limit", 156))
    default_max_tokens = int(cfg.get("max_tokens", 1024))
    k = int(cfg.get("k", 3))
    timeout = float(cfg.get("timeout", 90))
    out_root = Path(cfg.get("out_root", RUNS / "matrix"))
    if not out_root.is_absolute():
        out_root = ROOT / out_root

    report_to = str(cfg.get("report_to", "wandb")).lower()
    wandb_on = report_to != "none"
    project = str(cfg.get("wandb_project", ea.DEFAULT_PROJECT))
    entity = str(cfg.get("wandb_entity", "comp4901b-project"))
    default_progress = int(a.progress_every if a.progress_every is not None
                           else cfg.get("progress_every", 25))

    models = cfg.get("models") or {}
    if a.only:
        wanted = {x.strip() for x in a.only.split(",") if x.strip()}
        models = {k2: v for k2, v in models.items() if k2 in wanted}
        missing = wanted - set(models)
        if missing:
            raise SystemExit(f"[matrix] unknown model labels: {sorted(missing)}")

    from .eval_verilogeval import evaluate

    for label, entry in models.items():
        run_dir = out_root / label
        model_conditions = tuple(entry.get("conditions") or conditions)
        expected = limit * len(model_conditions)
        max_tokens = int(entry.get("max_tokens", default_max_tokens))
        prompt_format = entry.get("prompt_format", "code")

        if wandb_on and not a.no_wandb_resume and not a.force:
            ea.pull(label, run_dir, project=project, entity=entity,
                    prompt_format=prompt_format, max_tokens=max_tokens, quiet=True)

        have = ea.count_predictions(run_dir / "predictions.jsonl")
        if have >= expected and not a.force:
            print(f"[matrix] {label}: {have}/{expected} predictions, skipping")
            continue
        print(f"\n[matrix] === {label}: {entry['model']} ===")
        print(f"[matrix] {label}: {have}/{expected} predictions, "
              f"format={prompt_format} max_tokens={max_tokens}")

        gen = _make_gen(entry, max_tokens)
        progress_every = int(entry.get("progress_every", default_progress))
        tracker = ea.EvalTracker(
            label,
            model=entry["model"],
            run_dir=run_dir,
            expected=expected,
            conditions=model_conditions,
            prompt_format=prompt_format,
            max_tokens=max_tokens,
            project=project,
            entity=entity,
            progress_every=progress_every,
            enabled=wandb_on,
        )
        tracker.start()
        try:
            metrics = evaluate(
                gen,
                conditions=model_conditions,
                limit=limit,
                k=k,
                out_dir=run_dir,
                model_name=f"{label}:{entry['model']}",
                timeout=timeout,
                resume=not a.force,
                prompt_format=prompt_format,
                max_tokens=max_tokens,
                on_progress=tracker.on_progress,
                progress_every=progress_every,
            )
        except BaseException:
            tracker.close()
            raise
        tracker.finish(metrics)

    if a.no_analyze:
        return 0

    specs = [f"{label}={out_root / label}" for label in models
             if (out_root / label / "predictions.jsonl").exists()]
    if len(specs) < 2:
        print("[matrix] need at least two completed runs to analyse")
        return 0

    from .analysis import main as analysis_main

    print("\n[matrix] === paired analysis ===")
    extra = [
        "--primary", str(cfg.get("primary_condition", "rag")),
        "--exclude", str(cfg.get("exclude", "Prob099")),
        "--out", str(out_root / "analysis"),
    ]
    if wandb_on:
        extra += ["--wandb", "--wandb-project", project]
        if entity:
            extra += ["--wandb-entity", str(entity)]
    return analysis_main(specs + extra)


if __name__ == "__main__":
    raise SystemExit(main())
