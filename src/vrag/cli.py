"""Unified CLI. Notebooks and shell scripts should only call this."""
from __future__ import annotations

import argparse
import sys


def main(argv: list[str] | None = None) -> int:
    argv = argv if argv is not None else sys.argv[1:]
    ap = argparse.ArgumentParser(prog="vrag")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("download", help="fetch CodeV-R1 + VerilogEval")
    sub.add_parser("inspect", help="dataset statistics")
    p = sub.add_parser("sft-prep", help="build code-only or CoT SFT parquet")
    p.add_argument("--limit", type=int, default=3000)
    p.add_argument("--max-tokens", type=int, default=None,
                   help="sequence cap; default 2048 for code, 8192 for cot")
    p.add_argument("--format", choices=["code", "cot"], default="code")
    p.add_argument("--out", default=None)
    p.add_argument("--stats-only", action="store_true",
                   help="write the stats sidecar without rewriting the parquet")
    p = sub.add_parser("sft-stratify", help="length-stratified subset of the CoT parquet")
    p.add_argument("--src", default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--per-bucket", type=int, default=3000)
    p.add_argument("--edges", default="2048,4096,6144,8192")
    p.add_argument("--seed", type=int, default=3407)
    p.add_argument("--stats-only", action="store_true",
                   help="write the stats sidecar without rewriting the subset")
    p = sub.add_parser("data-audit", help="train/eval contamination audit (report only)")
    p.add_argument("--sft", nargs="*", default=None,
                   help="SFT parquets (default: the three shipped ones)")
    p.add_argument("--grpo", nargs="*", default=None,
                   help="GRPO parquets (default: train + val)")
    p.add_argument("--n", type=int, default=8, help="shingle size in words")
    p.add_argument("--threshold", type=float, default=0.7,
                   help="containment floor for a near-duplicate flag")
    p.add_argument("--min-jaccard", type=float, default=0.5,
                   help="also require this Jaccard (guards against short ref modules)")
    p.add_argument("--top", type=int, default=10, help="worst pairs kept per source")
    p.add_argument("--out", default=None)
    p.add_argument("--md", default=None)
    p = sub.add_parser("grpo-prep", help="build + gate GRPO parquet")
    p.add_argument("--split", choices=["train", "val"], default="train")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--no-mutant", action="store_true")
    p = sub.add_parser("eval", help="run VerilogEval conditions")
    p.add_argument("--backend", choices=["lmstudio", "hf"], default="lmstudio")
    p.add_argument("--model", default="qwen2.5-coder-1.5b-instruct-mlx")
    p.add_argument("--adapter", default=None)
    p.add_argument("--conditions", default="none,rag,random")
    p.add_argument("--limit", type=int, default=5)
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--prompt-format", choices=["code", "cot"], default="code")
    p.add_argument("--out", default=None)
    p.add_argument("--fresh", action="store_true")
    p = sub.add_parser("sft", help="Unsloth QLoRA SFT (GPU)")
    p.add_argument("--config", required=True)
    p.add_argument("--max-steps", type=int, default=-1)
    p.add_argument("--limit", type=int, default=0,
                   help="smoke test: only the first N rows")
    p.add_argument("--resume", default=None)
    p = sub.add_parser("sft-merge", help="merge a saved LoRA checkpoint (GPU, minutes)")
    p.add_argument("--checkpoint", required=True,
                   help="runs/<run>/checkpoint-N, runs/<run>/adapter, or adapter_config.json")
    p.add_argument("--out", default=None, help="default: <checkpoint parent>/merged")
    p.add_argument("--max-seq", type=int, default=0, help="0 = read train_meta.json")
    p.add_argument("--dtype", default="auto", help="auto|float16|bfloat16")
    p = sub.add_parser("ckpt", help="checkpoint persistence via W&B Artifacts")
    ck = p.add_subparsers(dest="ckpt_cmd", required=True)
    pp = ck.add_parser("push", help="upload one checkpoint as an artifact version")
    pp.add_argument("--run", required=True,
                    help="run dir (contains checkpoint-N) or the checkpoint dir itself")
    pp.add_argument("--step", type=int, default=None, help="default: latest checkpoint")
    pp.add_argument("--run-name", default=None, help="default: run dir basename")
    pp.add_argument("--project", default="group-project")
    pp.add_argument("--entity", default="comp4901b-project")
    pp.add_argument("--adapter-only", action="store_true",
                    help="skip optimizer/scheduler state (~81 MB instead of ~129 MB)")
    pp.add_argument("--alias", action="append", default=None,
                    help="extra alias (step-<N> and latest are always added)")
    pp.add_argument("--source-run", default=None, help="provenance, e.g. old W&B run id")
    pp.add_argument("--dry-run", action="store_true", help="print the file list, do not upload")
    pl = ck.add_parser("pull", help="download one checkpoint")
    pl.add_argument("--run-name", required=True)
    pl.add_argument("--step", type=int, default=None)
    pl.add_argument("--latest", action="store_true")
    pl.add_argument("--dest", default="runs", help="run dir; writes <dest>/checkpoint-<step>")
    pl.add_argument("--project", default="group-project")
    pl.add_argument("--entity", default="comp4901b-project")
    pl.add_argument("--no-verify", action="store_true", help="skip the manifest sha256 check")
    pls = ck.add_parser("list", help="list checkpoint versions of a run")
    pls.add_argument("--run-name", required=True)
    pls.add_argument("--project", default="group-project")
    pls.add_argument("--entity", default="comp4901b-project")
    p = sub.add_parser("grpo", help="GRPO with functional reward (GPU)")
    p.add_argument("--config", required=True)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--resume", default=None)
    p = sub.add_parser("kb-fetch", help="fetch the pinned learn_verilog corpus")
    p.add_argument("--sha", default=None)
    p.add_argument("--force", action="store_true")
    p.add_argument("--list", action="store_true", help="list selected files and exit")
    p = sub.add_parser("kb-build", help="build the attributable KB, then audit it")
    p.add_argument("--src", default=None)
    p.add_argument("--no-decontam", action="store_true")
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--show", type=int, default=3)
    p = sub.add_parser("kb-audit", help="audit an existing KB (retrieval, harm, contamination)")
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--show", type=int, default=3)
    p.add_argument("--kb-dir", default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--write-labels", type=int, default=0)
    p.add_argument("--force", action="store_true")
    p = sub.add_parser("analysis", help="paired stats over eval runs")
    p.add_argument("runs", nargs="+", help="label=run_dir (first label is base)")
    p.add_argument("--primary", default="rag")
    p.add_argument("--exclude", default="Prob099")
    p.add_argument("--n-boot", type=int, default=10000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None)
    p = sub.add_parser("eval-matrix", help="run every model x condition, then analyse")
    p.add_argument("--config", default="configs/eval_matrix.yaml")
    p.add_argument("--only", default=None)
    p.add_argument("--no-analyze", action="store_true")
    p.add_argument("--force", action="store_true")
    p.add_argument("--progress-every", type=int, default=None,
                   help="upload a predictions snapshot every N rows")
    p.add_argument("--no-wandb-resume", action="store_true",
                   help="do not pull eval-<label>-preds:latest before evaluating")
    p = sub.add_parser("eval-push", help="upload predictions.jsonl as a W&B artifact")
    p.add_argument("--label", required=True)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--project", default="group-project")
    p.add_argument("--entity", default="comp4901b-project")
    p.add_argument("--run-id", default=None, help="attach to an existing eval-<label> run")
    p.add_argument("--max-tokens", type=int, default=None,
                   help="generation budget used for this run (provenance)")
    p.add_argument("--expected", type=int, default=None,
                   help="total rows; default: metrics.json or progress.json")
    p.add_argument("--alias", action="append", default=None)
    p.add_argument("--note", default=None)
    p = sub.add_parser("eval-pull", help="download eval-<label>-preds:latest")
    p.add_argument("--label", required=True)
    p.add_argument("--dest", required=True)
    p.add_argument("--project", default="group-project")
    p.add_argument("--entity", default="comp4901b-project")
    p.add_argument("--replace", action="store_true",
                   help="overwrite dest/predictions.jsonl instead of merging")
    p = sub.add_parser("rl-pilot", help="GRPO learnable-band pilot")
    p.add_argument("rest", nargs=argparse.REMAINDER)
    p = sub.add_parser("preflight", help="environment + config checks, env snapshot")
    p.add_argument("--check-lmstudio", action="store_true")
    p.add_argument("--write", default=None)
    p.add_argument("--json", default=None)
    p = sub.add_parser("demo", help="launch the presentation Gradio demo")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--checkpoint", default="runs/sft_cot/checkpoint-1400")
    p.add_argument("--model", default="unsloth/Qwen2.5-Coder-1.5B-Instruct")
    p.add_argument("--project", default="COMP4901B-project")
    p.add_argument("--entity", default="lyeaon-team")
    p = sub.add_parser("smoke", help="local plumbing tests")
    p.add_argument("task", choices=["doctor", "reward-gate", "probe", "reward-check", "sft", "grpo"])
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--model", default=None)
    p.add_argument("--n", type=int, default=None)
    p.add_argument("--max-steps", type=int, default=None)

    a = ap.parse_args(argv)

    if a.cmd == "download":
        from .data.download import main as m

        return m([])
    if a.cmd == "inspect":
        from .data.inspect import main as m

        return m([])
    if a.cmd == "sft-prep":
        from .data.sft_prep import main as m

        args = ["--limit", str(a.limit), "--format", a.format]
        if a.max_tokens is not None:
            args += ["--max-tokens", str(a.max_tokens)]
        if a.out:
            args += ["--out", a.out]
        if a.stats_only:
            args.append("--stats-only")
        return m(args)
    if a.cmd == "sft-stratify":
        from .data.stratify import main as m

        args = ["--per-bucket", str(a.per_bucket), "--edges", a.edges,
                "--seed", str(a.seed)]
        if a.src:
            args += ["--src", a.src]
        if a.out:
            args += ["--out", a.out]
        if a.stats_only:
            args.append("--stats-only")
        return m(args)
    if a.cmd == "data-audit":
        from .data.audit import main as m

        args = ["--n", str(a.n), "--threshold", str(a.threshold),
                "--min-jaccard", str(a.min_jaccard), "--top", str(a.top)]
        if a.sft:
            args += ["--sft"] + list(a.sft)
        if a.grpo:
            args += ["--grpo"] + list(a.grpo)
        if a.out:
            args += ["--out", a.out]
        if a.md:
            args += ["--md", a.md]
        return m(args)
    if a.cmd == "grpo-prep":
        from .data.grpo_prep import main as m

        args = ["--split", a.split, "--workers", str(a.workers)]
        if a.limit is not None:
            args += ["--limit", str(a.limit)]
        if a.no_mutant:
            args.append("--no-mutant")
        return m(args)
    if a.cmd == "eval":
        from .eval_verilogeval import main as m

        args = ["--backend", a.backend, "--model", a.model,
                "--conditions", a.conditions, "--limit", str(a.limit),
                "--k", str(a.k), "--max-tokens", str(a.max_tokens),
                "--prompt-format", a.prompt_format]
        if a.adapter:
            args += ["--adapter", a.adapter]
        if a.out:
            args += ["--out", a.out]
        if a.fresh:
            args.append("--fresh")
        return m(args)
    if a.cmd == "sft":
        from .train_sft import main as m

        return m(["--config", a.config, "--max-steps", str(a.max_steps),
                  "--limit", str(a.limit)] +
                 (["--resume", a.resume] if a.resume else []))
    if a.cmd == "sft-merge":
        from .train_sft import merge_main as m

        args = ["--checkpoint", a.checkpoint]
        if a.out:
            args += ["--out", a.out]
        if a.max_seq:
            args += ["--max-seq", str(a.max_seq)]
        if a.dtype:
            args += ["--dtype", a.dtype]
        return m(args)
    if a.cmd == "ckpt":
        from . import checkpoint as ck

        if a.ckpt_cmd == "push":
            ck.push(
                run=a.run,
                step=a.step,
                run_name=a.run_name,
                project=a.project,
                entity=a.entity,
                adapter_only=a.adapter_only,
                aliases=a.alias,
                source_run=a.source_run,
                dry_run=a.dry_run,
            )
            return 0
        if a.ckpt_cmd == "pull":
            ck.pull(
                run_name=a.run_name,
                step=a.step,
                latest=a.latest,
                dest=a.dest,
                project=a.project,
                entity=a.entity,
                verify=not a.no_verify,
            )
            return 0
        ck.list_versions(run_name=a.run_name, project=a.project, entity=a.entity)
        return 0
    if a.cmd == "grpo":
        from .train_grpo import main as m

        return m(["--config", a.config] +
                 (["--max-steps", str(a.max_steps)] if a.max_steps is not None else []) +
                 (["--resume", a.resume] if a.resume else []))
    if a.cmd == "kb-fetch":
        from .kb_fetch import main as m

        args = []
        if a.sha:
            args += ["--sha", a.sha]
        if a.force:
            args.append("--force")
        if a.list:
            args.append("--list")
        return m(args)
    if a.cmd == "kb-build":
        from .kb_build import main as audit
        from .kb_build_v2 import main as build

        args = []
        if a.src:
            args += ["--src", a.src]
        if a.no_decontam:
            args.append("--no-decontam")
        rc = build(args)
        if rc:
            return rc
        return audit(["--k", str(a.k), "--show", str(a.show)])
    if a.cmd == "kb-audit":
        from .kb_build import main as m

        args = ["--k", str(a.k), "--show", str(a.show)]
        if a.kb_dir:
            args += ["--kb-dir", a.kb_dir]
        if a.out:
            args += ["--out", a.out]
        if a.write_labels:
            args += ["--write-labels", str(a.write_labels)]
        if a.force:
            args.append("--force")
        return m(args)
    if a.cmd == "analysis":
        from .analysis import main as m

        args = list(a.runs) + ["--primary", a.primary, "--exclude", a.exclude,
                               "--n-boot", str(a.n_boot), "--seed", str(a.seed)]
        if a.out:
            args += ["--out", a.out]
        return m(args)
    if a.cmd == "eval-matrix":
        from .eval_matrix import main as m

        args = ["--config", a.config]
        if a.only:
            args += ["--only", a.only]
        if a.no_analyze:
            args.append("--no-analyze")
        if a.force:
            args.append("--force")
        if a.progress_every is not None:
            args += ["--progress-every", str(a.progress_every)]
        if a.no_wandb_resume:
            args.append("--no-wandb-resume")
        return m(args)
    if a.cmd == "eval-push":
        from . import eval_artifacts as ea

        ea.push(
            label=a.label,
            run_dir=a.run_dir,
            project=a.project,
            entity=a.entity,
            run_id=a.run_id,
            max_tokens=a.max_tokens,
            expected=a.expected,
            aliases=a.alias,
            note=a.note,
        )
        return 0
    if a.cmd == "eval-pull":
        from . import eval_artifacts as ea

        stats = ea.pull(
            label=a.label,
            dest=a.dest,
            project=a.project,
            entity=a.entity,
            merge=not a.replace,
        )
        return 0 if stats is not None else 1
    if a.cmd == "rl-pilot":
        from .rl_pilot import main as m

        return m(a.rest)
    if a.cmd == "preflight":
        from .preflight import main as m

        args = []
        if a.check_lmstudio:
            args.append("--check-lmstudio")
        if a.write:
            args += ["--write", a.write]
        if a.json:
            args += ["--json", a.json]
        return m(args)
    if a.cmd == "demo":
        from .demo_app import main as m

        return m(
            host=a.host,
            port=a.port,
            checkpoint=a.checkpoint,
            model=a.model,
            project=a.project,
            entity=a.entity,
        )
    if a.cmd == "smoke":
        from .local_smoke import main as m

        args = [a.task]
        if a.limit is not None:
            args += ["--limit", str(a.limit)]
        if a.model:
            args += ["--model", a.model]
        if a.n is not None:
            args += ["--n", str(a.n)]
        if a.max_steps is not None:
            args += ["--max-steps", str(a.max_steps)]
        return m(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
