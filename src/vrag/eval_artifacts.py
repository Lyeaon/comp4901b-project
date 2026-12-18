"""Evaluation prediction snapshots via W&B Artifacts.

`/kaggle/working` is wiped when a session restarts, and a CoT evaluation of the
156-task matrix (156 x 3 generations at ~6.5k tokens) can outlast the 12 h cap.
`predictions.jsonl` is therefore uploaded as an artifact snapshot *during*
evaluation, and downloaded again at the start of the next session:

    vrag eval-push --label base --run-dir runs/matrix/base
    vrag eval-pull --label base --dest runs/matrix/base

Layout: one collection per model label (`eval-<label>-preds`), one version per
snapshot, aliases `latest` and `step-<n_done>` (plus `final` when complete).
Each version carries `predictions.jsonl`, `metrics.json` when it exists, and a
`progress.json` with the counts and the prompt/budget provenance.

The pure helpers (merge, count, progress payload) are unit-tested without W&B.
"""
from __future__ import annotations

import json
import os
import shutil
import tempfile
import time
from pathlib import Path

DEFAULT_PROJECT = "group-project"
DEFAULT_ENTITY = "comp4901b-project"
PRED = "predictions.jsonl"
METRICS = "metrics.json"
PROGRESS = "progress.json"


# --- pure helpers ------------------------------------------------------------

def artifact_name(label: str) -> str:
    return f"eval-{label}-preds"


def _rows(path: str | Path) -> list[dict]:
    """Parse a predictions file, dropping a half-written final line."""
    p = Path(path)
    if not p.is_file():
        return []
    blob = p.read_bytes()
    if blob and not blob.endswith(b"\n"):
        cut = blob.rfind(b"\n")
        blob = blob[: cut + 1] if cut >= 0 else b""
    rows: list[dict] = []
    for line in blob.decode("utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(r, dict) and "problem_id" in r and "condition" in r:
            rows.append(r)
    return rows


def count_predictions(path: str | Path) -> int:
    """Number of *valid* prediction rows (a partial tail is not counted)."""
    return len(_rows(path))


def merge_predictions(dest: str | Path, incoming: str | Path) -> dict:
    """Union of two prediction files, keyed by (problem_id, condition).

    Local rows win on conflict: they are at least as new as the snapshot, and a
    local re-run of the same pair is the one the current session produced.
    Rewrites `dest` atomically so a kill mid-merge cannot corrupt it.
    """
    dest = Path(dest)
    local = _rows(dest)
    remote = _rows(incoming)
    merged: dict[tuple[str, str], dict] = {}
    for r in remote:
        merged[(r["problem_id"], r["condition"])] = r
    before = len(merged)
    for r in local:
        merged[(r["problem_id"], r["condition"])] = r
    added = len(merged) - before

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for key in sorted(merged):
            f.write(json.dumps(merged[key], ensure_ascii=False) + "\n")
    os.replace(tmp, dest)
    return {"local": len(local), "remote": len(remote),
            "merged": len(merged), "added": added}


def _read_json(path: str | Path) -> dict | None:
    p = Path(path)
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def expected_for(run_dir: str | Path) -> int | None:
    """Total prediction count for a run: progress.json, then metrics.json."""
    prog = _read_json(Path(run_dir) / PROGRESS)
    if prog and prog.get("expected"):
        return int(prog["expected"])
    metrics = _read_json(Path(run_dir) / METRICS)
    if metrics:
        n = int(metrics.get("n_problems") or 0)
        conds = len(metrics.get("conditions") or {})
        if n and conds:
            return n * conds
    return None


def partial_from_metrics(metrics: dict | None) -> dict:
    out: dict[str, dict] = {}
    for cond, v in ((metrics or {}).get("conditions") or {}).items():
        out[cond] = {"n": v.get("n", 0), "pass": v.get("pass", 0),
                     "pass@1": v.get("pass@1", 0.0)}
    return out


def partial_from_rows(rows: list[dict]) -> dict:
    out: dict[str, dict] = {}
    for r in rows:
        d = out.setdefault(r["condition"], {"n": 0, "pass": 0})
        d["n"] += 1
        d["pass"] += int(r.get("status") == "pass")
    for d in out.values():
        d["pass@1"] = d["pass"] / d["n"] if d["n"] else 0.0
    return out


def metrics_summary(metrics: dict | None) -> dict:
    """Flat `condition/metric` keys for the W&B run summary."""
    summary: dict[str, float] = {}
    for cond, v in ((metrics or {}).get("conditions") or {}).items():
        for key in ("pass@1", "no_code_rate", "truncated_rate"):
            if key in v:
                summary[f"{cond}/{key}"] = v[key]
        summary[f"{cond}/n"] = v.get("n", 0)
    return summary


def write_progress(
    run_dir: str | Path,
    *,
    label: str,
    model: str,
    prompt_format: str,
    max_tokens: int | None,
    conditions,
    n_done: int,
    expected: int,
    complete: bool,
    partial: dict,
    note: str | None = None,
) -> dict:
    payload = {
        "label": label,
        "model": model,
        "prompt_format": prompt_format,
        "max_tokens": max_tokens,
        "conditions": list(conditions),
        "n_done": int(n_done),
        "expected": int(expected),
        "complete": bool(complete),
        "partial": partial,
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    if note:
        payload["note"] = note
    p = Path(run_dir) / PROGRESS
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                 encoding="utf-8")
    return payload


# --- W&B backend -------------------------------------------------------------

def _api(project: str, entity: str | None):
    import wandb

    overrides = {"project": project}
    if entity:
        overrides["entity"] = entity
    return wandb.Api(overrides=overrides)


def start_run(
    label: str,
    project: str = DEFAULT_PROJECT,
    entity: str | None = DEFAULT_ENTITY,
    run_id: str | None = None,
    job_type: str = "eval",
    config: dict | None = None,
):
    """One run per label; optionally resume an existing run id (eval-push)."""
    import wandb

    kwargs = {
        "project": project,
        "entity": entity,
        "name": f"eval-{label}",
        "job_type": job_type,
        "reinit": "create_new",
        "config": config or {},
    }
    if run_id:
        try:
            return wandb.init(id=run_id, resume="allow", **kwargs)
        except Exception as e:
            print(f"[eval-artifacts] WARNING: could not resume run {run_id}: "
                  f"{type(e).__name__}: {e}; creating a new run")
    return wandb.init(**kwargs)


def _log_artifact(run, label: str, run_dir: Path, payload: dict,
                  aliases: list[str]):
    import wandb

    art = wandb.Artifact(
        name=artifact_name(label),
        type="eval-predictions",
        description=(f"{label}: {payload['n_done']}/{payload['expected']} "
                     f"predictions"),
        metadata=payload,
    )
    for name in (PRED, METRICS, PROGRESS):
        f = run_dir / name
        if f.is_file():
            art.add_file(str(f), name=name)
    logged = run.log_artifact(art, aliases=aliases)
    logged.wait()
    return logged


def _aliases(n_done: int, expected: int, extra: list[str] | None = None) -> list[str]:
    names = ["latest", f"step-{n_done}"]
    if expected and n_done >= expected:
        names.append("final")
    for a in extra or []:
        if a not in names:
            names.append(a)
    return names


def push(
    label: str,
    run_dir: str | Path,
    project: str = DEFAULT_PROJECT,
    entity: str | None = DEFAULT_ENTITY,
    run_id: str | None = None,
    max_tokens: int | None = None,
    expected: int | None = None,
    aliases: list[str] | None = None,
    job_type: str = "eval",
    note: str | None = None,
) -> dict:
    """Upload one full snapshot of `predictions.jsonl` (+ metrics/progress)."""
    run_dir = Path(run_dir)
    pred = run_dir / PRED
    if not pred.is_file():
        raise SystemExit(f"[eval-artifacts] {pred} not found")
    rows = _rows(pred)
    if not rows:
        raise SystemExit(f"[eval-artifacts] {pred} has no valid rows")
    n_done = len(rows)
    expected = int(expected or expected_for(run_dir) or n_done)
    metrics = _read_json(run_dir / METRICS)
    prompt_format = str((metrics or {}).get("prompt_format") or "code")
    if max_tokens is None:
        max_tokens = (metrics or {}).get("max_tokens")
    partial = partial_from_metrics(metrics) if metrics else partial_from_rows(rows)
    complete = n_done >= expected

    payload = write_progress(
        run_dir, label=label, model=str((metrics or {}).get("model") or label),
        prompt_format=prompt_format, max_tokens=max_tokens,
        conditions=sorted(partial), n_done=n_done, expected=expected,
        complete=complete, partial=partial, note=note,
    )
    names = _aliases(n_done, expected, aliases)
    print(f"[eval-artifacts] {label}: {n_done}/{expected} rows, "
          f"format={prompt_format} max_tokens={max_tokens}")
    print(f"[eval-artifacts] target={project}/{artifact_name(label)} "
          f"aliases={names}")

    run = start_run(label, project, entity, run_id, job_type=job_type,
                    config={"label": label, "n_done": n_done,
                            "expected": expected, "prompt_format": prompt_format,
                            "max_tokens": max_tokens})
    try:
        logged = _log_artifact(run, label, run_dir, payload, names)
    finally:
        run.finish()

    print(f"[eval-artifacts] uploaded {artifact_name(label)} "
          f"{getattr(logged, 'version', '?')}")
    return {"artifact": artifact_name(label), "n_done": n_done,
            "expected": expected, "aliases": names,
            "version": getattr(logged, "version", None),
            "digest": getattr(logged, "digest", None)}


def pull(
    label: str,
    dest: str | Path,
    project: str = DEFAULT_PROJECT,
    entity: str | None = DEFAULT_ENTITY,
    merge: bool = True,
    prompt_format: str | None = None,
    max_tokens: int | None = None,
    quiet: bool = False,
) -> dict | None:
    """Download `eval-<label>-preds:latest` and merge it into `dest`.

    Refuses to merge when the snapshot was produced with a different prompt
    format or generation budget: mixing those rows would silently invalidate the
    comparison. Returns None when there is no snapshot (first session).
    """
    try:
        import wandb  # noqa: F401
    except ModuleNotFoundError:
        if not quiet:
            print("[eval-artifacts] wandb not installed; skipping pull")
        return None

    api = _api(project, entity)
    try:
        art = api.artifact(f"{artifact_name(label)}:latest")
    except Exception as e:  # no artifact yet (normal on the first session)
        if not quiet:
            print(f"[eval-artifacts] no snapshot for {label}: "
                  f"{type(e).__name__}: {e}")
        return None

    with tempfile.TemporaryDirectory(prefix="vrag-eval-pull-") as td:
        root = Path(art.download(root=td))
        src = root / PRED
        if not src.is_file():
            hits = sorted(root.glob(f"**/{PRED}"))
            if not hits:
                print(f"[eval-artifacts] {label}: artifact has no {PRED}")
                return None
            src = hits[0]
        prog = _read_json(src.parent / PROGRESS) or {}
        if prompt_format and prog.get("prompt_format") not in (None, prompt_format):
            print(f"[eval-artifacts] {label}: snapshot prompt_format="
                  f"{prog.get('prompt_format')} != {prompt_format}; not merging "
                  f"(use --fresh / --force to discard it)")
            return None
        if max_tokens is not None and prog.get("max_tokens") not in (None, max_tokens):
            print(f"[eval-artifacts] {label}: snapshot max_tokens="
                  f"{prog.get('max_tokens')} != {max_tokens}; not merging "
                  f"(use --fresh / --force to discard it)")
            return None

        dest = Path(dest)
        dest.mkdir(parents=True, exist_ok=True)
        local = dest / PRED
        if merge and local.is_file():
            stats = merge_predictions(local, src)
        else:
            shutil.copy2(src, local)
            stats = {"local": 0, "remote": len(_rows(src)),
                     "merged": len(_rows(src)), "added": len(_rows(src))}
        for name in (PROGRESS,):
            f = src.parent / name
            if f.is_file():
                shutil.copy2(f, dest / name)

    if not quiet:
        print(f"[eval-artifacts] pulled {artifact_name(label)}:latest -> "
              f"{dest} ({stats['merged']} rows, +{stats['added']})")
    return stats


# --- trainer/eval integration ------------------------------------------------

class EvalTracker:
    """Per-model W&B run + periodic prediction snapshots.

    `eval_matrix` starts one tracker per model before generation, so progress
    artifacts attach to the same `eval-<label>` run that later receives the
    final metrics. Upload failures are warnings: a flaky W&B endpoint must not
    throw away hours of generation.
    """

    def __init__(
        self,
        label: str,
        *,
        model: str,
        run_dir: str | Path,
        expected: int,
        conditions,
        prompt_format: str = "code",
        max_tokens: int | None = None,
        project: str = DEFAULT_PROJECT,
        entity: str | None = DEFAULT_ENTITY,
        progress_every: int = 25,
        enabled: bool = True,
        note: str | None = None,
    ):
        self.label = label
        self.model = model
        self.run_dir = Path(run_dir)
        self.expected = int(expected)
        self.conditions = list(conditions)
        self.prompt_format = prompt_format
        self.max_tokens = max_tokens
        self.project = project
        self.entity = entity
        self.progress_every = max(0, int(progress_every))
        self.enabled = bool(enabled)
        self.note = note
        self._run = None
        self._last = -1

    def start(self):
        if not self.enabled:
            return None
        self._run = start_run(
            self.label, self.project, self.entity, job_type="eval",
            config={
                "label": self.label,
                "model": self.model,
                "prompt_format": self.prompt_format,
                "max_tokens": self.max_tokens,
                "conditions": self.conditions,
                "expected": self.expected,
            },
        )
        return self._run

    def on_progress(self, n_done: int, stats: dict) -> None:
        if not self.enabled or self._run is None or self.progress_every <= 0:
            return
        if n_done % self.progress_every != 0 or n_done == self._last:
            return
        self._last = n_done
        self._snapshot(n_done, stats, complete=n_done >= self.expected)

    def _snapshot(self, n_done: int, stats: dict, complete: bool) -> None:
        partial = {
            cond: {"n": v.get("n", 0), "pass": v.get("pass", 0),
                   "pass@1": (v.get("pass", 0) / v["n"] if v.get("n") else 0.0)}
            for cond, v in (stats or {}).items()
        }
        payload = write_progress(
            self.run_dir, label=self.label, model=self.model,
            prompt_format=self.prompt_format, max_tokens=self.max_tokens,
            conditions=self.conditions, n_done=n_done,
            expected=self.expected, complete=complete, partial=partial,
            note=self.note,
        )
        names = _aliases(n_done, self.expected)
        try:
            logged = _log_artifact(self._run, self.label, self.run_dir, payload, names)
            print(f"[eval-artifacts] snapshot {self.label} "
                  f"{n_done}/{self.expected} -> "
                  f"{getattr(logged, 'version', '?')} ({','.join(names)})")
        except Exception as e:  # never kill an evaluation over W&B
            print(f"[eval-artifacts] WARNING: snapshot failed at {n_done}: "
                  f"{type(e).__name__}: {e}")

    def finish(self, metrics: dict | None = None) -> None:
        if not self.enabled or self._run is None:
            return
        try:
            if metrics:
                summary = metrics_summary(metrics)
                self._run.log(summary)
                self._run.summary.update(summary)
                n_done = sum(int(v.get("n", 0))
                             for v in (metrics.get("conditions") or {}).values())
                self._snapshot(n_done, metrics.get("conditions") or {},
                               complete=n_done >= self.expected)
        finally:
            self.close()

    def close(self) -> None:
        if self._run is not None:
            try:
                self._run.finish()
            finally:
                self._run = None
