"""Checkpoint persistence via W&B Artifacts.

Kaggle wipes ``/kaggle/working`` at the start of every session, so a 12 h run
that dies at the cap loses its checkpoints unless they were shipped somewhere
else. This module uploads a *full* Trainer checkpoint (adapter + optimizer +
trainer state, so ``--resume`` works later) to a W&B artifact collection and
restores it in the next session:

    vrag ckpt push --run runs/sft_cot --step 1400
    vrag ckpt pull --run-name train-sft-cot --step 1400 --dest runs/sft_cot

Layout: one collection per run (``<run-name>-ckpt``), one *version* per
checkpoint, aliases ``step-<N>``, ``latest`` (and ``final`` when the trainer
asks for it). Each version carries a ``manifest.json`` with size + sha256 per
file, so a truncated upload is detectable on pull.

``wandb`` is imported lazily: the pure helpers are unit-tested on the Mac.
"""
from __future__ import annotations

import hashlib
import json
import os
import queue
import shutil
import tempfile
import threading
import time
from pathlib import Path

from transformers import TrainerCallback

MANIFEST = "manifest.json"
DEFAULT_PROJECT = "group-project"
DEFAULT_ENTITY = "comp4901b-project"

# Enough to run the adapter for inference; everything else is resume state.
ADAPTER_FILES = (
    "adapter_config.json",
    "adapter_model.safetensors",
    "adapter_model.bin",
    "chat_template.jinja",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "README.md",
)


# --- pure helpers ------------------------------------------------------------

def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def checkpoint_step(path: str | Path) -> int | None:
    """`checkpoint-1400` -> 1400; otherwise fall back to trainer_state.json."""
    p = Path(path)
    if p.name.startswith("checkpoint-"):
        try:
            return int(p.name.split("-", 1)[1])
        except ValueError:
            pass
    state = p / "trainer_state.json"
    if state.is_file():
        try:
            return int(json.loads(state.read_text(encoding="utf-8"))["global_step"])
        except (KeyError, ValueError, TypeError, json.JSONDecodeError):
            pass
    return None


def run_name_for(path: str | Path) -> str:
    """`runs/sft_cot/checkpoint-1400` -> `sft_cot`."""
    p = Path(path)
    return p.parent.name if p.name.startswith("checkpoint-") else p.name


def resolve_checkpoint(run: str | Path, step: int | None = None) -> Path:
    """Accept a run dir, a `checkpoint-N` dir, or an adapter dir."""
    p = Path(run)
    if not p.is_dir():
        raise SystemExit(f"[ckpt] no such run/checkpoint: {p}")
    if (p / "adapter_config.json").is_file():
        return p
    if step is not None:
        ckpt = p / f"checkpoint-{step}"
        if (ckpt / "adapter_config.json").is_file():
            return ckpt
        raise SystemExit(f"[ckpt] {ckpt} does not exist (or has no adapter_config.json)")
    found: list[tuple[int, Path]] = []
    for c in p.glob("checkpoint-*"):
        s = checkpoint_step(c)
        if s is not None and (c / "adapter_config.json").is_file():
            found.append((s, c))
    if not found:
        raise SystemExit(f"[ckpt] no checkpoint-* with adapter_config.json under {p}")
    return max(found)[1]


def find_adapter_dir(root: str | Path) -> Path | None:
    """Artifact roots differ (`files at root` vs `checkpoint-1400/...`)."""
    root = Path(root)
    if (root / "adapter_config.json").is_file():
        return root
    hits = sorted(root.glob("**/adapter_config.json"))
    return hits[0].parent if hits else None


def upload_interval(cfg) -> int:
    """`checkpoint_upload_steps: 0` (default) means 'same as save_steps'."""
    raw = int(cfg.get("checkpoint_upload_steps", 0) or 0)
    return raw if raw > 0 else int(cfg.get("save_steps", 100))


def build_manifest(path: str | Path) -> dict:
    p = Path(path)
    files = {}
    for f in sorted(p.iterdir()):
        if f.is_file() and f.name != MANIFEST:
            files[f.name] = {"size": f.stat().st_size, "sha256": sha256_file(f)}
    return {"created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "files": files}


def write_manifest(path: str | Path) -> dict:
    p = Path(path)
    m = build_manifest(p)
    (p / MANIFEST).write_text(json.dumps(m, indent=2) + "\n", encoding="utf-8")
    return m


def verify_manifest(path: str | Path) -> tuple[bool, list[str]]:
    """Return (ok, problems). Missing manifest is not an error."""
    p = Path(path)
    mf = p / MANIFEST
    if not mf.is_file():
        return True, []
    try:
        expected = json.loads(mf.read_text(encoding="utf-8")).get("files", {})
    except json.JSONDecodeError as e:
        return False, [f"manifest.json is not valid JSON: {e}"]
    problems: list[str] = []
    for name, meta in expected.items():
        f = p / name
        if not f.is_file():
            problems.append(f"missing {name}")
            continue
        size = f.stat().st_size
        if meta.get("size") not in (None, size):
            problems.append(f"{name}: size {size} != {meta['size']}")
        if meta.get("sha256") and sha256_file(f) != meta["sha256"]:
            problems.append(f"{name}: sha256 mismatch")
    return not problems, problems


def _checkpoint_meta(ckpt: Path, run_name: str, step: int | None) -> dict:
    meta: dict = {"run": run_name, "step": step, "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    try:
        ac = json.loads((ckpt / "adapter_config.json").read_text(encoding="utf-8"))
        meta["base_model"] = ac.get("base_model_name_or_path")
        meta["lora_r"] = ac.get("r")
    except (OSError, json.JSONDecodeError):
        pass
    try:
        ts = json.loads((ckpt / "trainer_state.json").read_text(encoding="utf-8"))
        meta["epoch"] = ts.get("epoch")
        hist = ts.get("log_history") or []
        if hist:
            meta["last_loss"] = hist[-1].get("loss")
    except (OSError, json.JSONDecodeError):
        pass
    return meta


def _stage(src: Path, files: list[Path], stage: Path) -> None:
    """Hardlink (or copy) the checkpoint into a stable dir for upload.

    The trainer rotates old checkpoints (`save_total_limit=2`) and keeps writing
    into the current one; uploading from a staging dir avoids reading a file
    that is being deleted or rewritten.
    """
    for f in files:
        dst = stage / f.name
        try:
            os.link(f, dst)
        except OSError:
            shutil.copy2(f, dst)


def _files_for(ckpt: Path, adapter_only: bool) -> list[Path]:
    files = [f for f in sorted(ckpt.iterdir()) if f.is_file() and f.name != MANIFEST]
    if adapter_only:
        files = [f for f in files if f.name in ADAPTER_FILES]
    return files


# --- W&B backend -------------------------------------------------------------

def _api(project: str, entity: str | None):
    import wandb

    overrides = {"project": project}
    if entity:
        overrides["entity"] = entity
    return wandb.Api(overrides=overrides)


def _log_artifact(wb_run, stage: Path, *, step: int | None, run_name: str,
                  adapter_only: bool, aliases: list[str], meta: dict):
    import wandb

    art = wandb.Artifact(
        name=f"{run_name}-ckpt",
        type="model",
        description=f"{run_name} checkpoint-{step}",
        metadata=meta,
    )
    for f in sorted(stage.iterdir()):
        art.add_file(str(f), name=f.name)
    logged = wb_run.log_artifact(art, aliases=aliases)
    logged.wait()
    return logged


def push(
    run: str | Path,
    step: int | None = None,
    run_name: str | None = None,
    project: str = DEFAULT_PROJECT,
    entity: str | None = DEFAULT_ENTITY,
    adapter_only: bool = False,
    aliases: list[str] | None = None,
    source_run: str | None = None,
    dry_run: bool = False,
) -> dict:
    """Upload one checkpoint as a new artifact version."""
    ckpt = resolve_checkpoint(run, step)
    step = step if step is not None else checkpoint_step(ckpt)
    run_name = run_name or run_name_for(ckpt)
    art_name = f"{run_name}-ckpt"
    files = _files_for(ckpt, adapter_only)
    if not files:
        raise SystemExit(f"[ckpt] nothing to upload in {ckpt}")

    total = sum(f.stat().st_size for f in files)
    print(f"[ckpt] run={run_name} step={step} files={len(files)} bytes={total:,}")
    print(f"[ckpt] target={project}/{art_name}:step-{step}")
    if dry_run:
        for f in files:
            print(f"[ckpt]   {f.name} {f.stat().st_size:,}")
        return {"dry_run": True, "artifact": art_name, "step": step}

    import wandb

    with tempfile.TemporaryDirectory(prefix="vrag-ckpt-") as td:
        stage = Path(td)
        _stage(ckpt, files, stage)
        manifest = write_manifest(stage)
        meta = _checkpoint_meta(ckpt, run_name, step)
        meta.update({
            "adapter_only": adapter_only,
            "source_run": source_run or "",
            "manifest_created_at": manifest["created_at"],
        })
        aliases = list(aliases or [])
        for a in (f"step-{step}", "latest"):
            if a not in aliases:
                aliases.append(a)

        wb_run = wandb.init(
            project=project,
            entity=entity,
            name=run_name,
            job_type="checkpoint",
            reinit="create_new",
            config={"step": step, "run": run_name, "adapter_only": adapter_only},
        )
        try:
            logged = _log_artifact(
                wb_run, stage, step=step, run_name=run_name,
                adapter_only=adapter_only, aliases=aliases, meta=meta,
            )
        finally:
            wb_run.finish()

    digest = getattr(logged, "digest", None)
    print(f"[ckpt] uploaded {art_name} v{getattr(logged, 'version', '?')} "
          f"aliases={aliases} digest={digest}")
    return {"artifact": art_name, "step": step, "aliases": aliases, "digest": digest}


def pull(
    run_name: str,
    step: int | None = None,
    latest: bool = False,
    dest: str | Path = "runs",
    project: str = DEFAULT_PROJECT,
    entity: str | None = DEFAULT_ENTITY,
    verify: bool = True,
) -> Path:
    """Download one checkpoint into `<dest>/checkpoint-<step>`."""
    if not latest and step is None:
        raise SystemExit("[ckpt] pull needs --step N or --latest")
    art_name = f"{run_name}-ckpt"
    alias = "latest" if latest else f"step-{step}"
    api = _api(project, entity)
    art = api.artifact(f"{art_name}:{alias}")
    step = step if step is not None else art.metadata.get("step")

    with tempfile.TemporaryDirectory(prefix="vrag-pull-") as td:
        root = Path(art.download(root=td))
        src = find_adapter_dir(root) or root
        target = Path(dest) / f"checkpoint-{step}"
        if target.exists():
            print(f"[ckpt] {target} exists; overwriting files")
        target.mkdir(parents=True, exist_ok=True)
        for f in src.iterdir():
            if f.is_file():
                shutil.copy2(f, target / f.name)
    if verify:
        ok, problems = verify_manifest(target)
        if not ok:
            raise SystemExit(f"[ckpt] manifest check failed for {target}: {problems}")
        print(f"[ckpt] manifest ok -> {target}")
    print(f"[ckpt] pulled {art_name}:{alias} -> {target}")
    return target


def list_versions(
    run_name: str,
    project: str = DEFAULT_PROJECT,
    entity: str | None = DEFAULT_ENTITY,
) -> list[dict]:
    api = _api(project, entity)
    versions = api.artifacts("model", f"{run_name}-ckpt")
    out = []
    for v in versions:
        out.append({
            "version": getattr(v, "version", "?"),
            "aliases": list(getattr(v, "aliases", []) or []),
            "step": (v.metadata or {}).get("step"),
            "created_at": getattr(v, "created_at", None),
            "size": getattr(v, "size", None),
        })
    for row in out:
        print(f"{row['version']:<6} step={str(row['step']):<6} "
              f"aliases={','.join(row['aliases']) or '-'} size={row['size']}")
    if not out:
        print(f"[ckpt] no versions for {project}/{run_name}-ckpt")
    return out


# --- trainer integration -----------------------------------------------------

_STOP = object()


class CheckpointUploader:
    """Upload checkpoints from a background thread while training continues.

    The queue holds at most one pending checkpoint: if uploads fall behind, the
    older pending one is dropped (it is superseded by the newer step anyway).
    The final checkpoint is uploaded synchronously in `flush()`.
    """

    def __init__(
        self,
        project: str = DEFAULT_PROJECT,
        entity: str | None = DEFAULT_ENTITY,
        run_name: str = "run",
        interval: int = 100,
        adapter_only: bool = False,
        staging_root: str | Path | None = None,
        flush_timeout: float = 1800.0,
    ):
        self.project = project
        self.entity = entity
        self.run_name = run_name
        self.interval = max(0, int(interval))
        self.adapter_only = adapter_only
        self.staging_root = Path(staging_root) if staging_root else None
        self.flush_timeout = flush_timeout
        self.errors: list[tuple[int, str]] = []
        self._q: queue.Queue = queue.Queue(maxsize=1)
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._run = None

    def ensure_run(self):
        if self._run is not None:
            return self._run
        import wandb

        if wandb.run is None:
            # `report_to: none` but checkpoint_upload: wandb -> own run.
            self._run = wandb.init(
                project=self.project,
                entity=self.entity,
                name=self.run_name,
                job_type="train",
                reinit="create_new",
            )
        else:
            self._run = wandb.run
        return self._run

    def _start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(
                target=self._loop, name="vrag-ckpt", daemon=True
            )
            self._thread.start()

    def _stage_checkpoint(self, ckpt_dir: str | Path, step: int) -> Path:
        ckpt = Path(ckpt_dir)
        root = self.staging_root or (ckpt.parent / ".ckpt_upload")
        root.mkdir(parents=True, exist_ok=True)
        # One unique dir per enqueue. `on_save(step)` and `on_train_end(final)`
        # can stage the same step while the worker is still uploading it; a
        # shared `step-<N>` path let the second stage delete the first one's
        # manifest mid-upload, which lost the final checkpoint.
        stage = Path(tempfile.mkdtemp(prefix=f"step-{step}-", dir=root))
        _stage(ckpt, _files_for(ckpt, self.adapter_only), stage)
        write_manifest(stage)
        return stage

    def enqueue(self, ckpt_dir: str | Path, step: int,
                aliases: list[str] | None = None) -> bool:
        """Stage + queue a checkpoint. Returns False when the interval skips it."""
        if self.interval > 0 and step % self.interval != 0 and not aliases:
            return False
        stage = self._stage_checkpoint(ckpt_dir, step)
        self._start()
        try:
            old = self._q.get_nowait()
        except queue.Empty:
            old = None
        if old is not None:
            shutil.rmtree(old[1], ignore_errors=True)
            print(f"[ckpt] superseded pending upload for step {old[0]}")
        self._q.put((step, stage, list(aliases or [])))
        return True

    def _loop(self) -> None:
        while True:
            item = self._q.get()
            if item is _STOP:
                self._q.task_done()
                return
            step, stage, aliases = item
            try:
                self._upload(step, stage, aliases)
            except Exception as e:  # never kill a 12 h run over W&B
                self.errors.append((step, str(e)))
                print(f"[ckpt] WARNING: upload failed at step {step}: "
                      f"{type(e).__name__}: {e}")
            finally:
                shutil.rmtree(stage, ignore_errors=True)
                self._q.task_done()

    def _upload(self, step: int, stage: Path, aliases: list[str]) -> None:
        run = self.ensure_run()
        meta = _checkpoint_meta(stage, self.run_name, step)
        meta.update({"adapter_only": self.adapter_only, "source_run": ""})
        names = list(aliases)
        for a in (f"step-{step}", "latest"):
            if a not in names:
                names.append(a)
        with self._lock:
            _log_artifact(run, stage, step=step, run_name=self.run_name,
                          adapter_only=self.adapter_only, aliases=names, meta=meta)
        print(f"[ckpt] uploaded {self.run_name}-ckpt step={step} aliases={names}")

    def flush(self) -> None:
        if self._thread is None:
            return
        deadline = time.monotonic() + self.flush_timeout
        while self._q.unfinished_tasks and time.monotonic() < deadline:
            time.sleep(0.2)
        if self._q.unfinished_tasks:
            print(f"[ckpt] WARNING: upload queue still busy after "
                  f"{self.flush_timeout:.0f}s; abandoning the last upload")
        try:
            self._q.put(_STOP, timeout=max(1.0, deadline - time.monotonic()))
        except queue.Full:
            print("[ckpt] WARNING: could not enqueue stop; thread left running")
            return
        self._thread.join(timeout=max(1.0, deadline - time.monotonic()))
        if self._thread.is_alive():
            print(f"[ckpt] WARNING: uploader still running after "
                  f"{self.flush_timeout:.0f}s")
        self._thread = None

    close = flush


class CheckpointCallback(TrainerCallback):
    """HF Trainer callback: stage on save, upload in the background."""

    def __init__(self, uploader: CheckpointUploader):
        self.uploader = uploader
        self._final_step: int | None = None
        self._final_enqueued = False

    def on_train_begin(self, args, state, control, **kwargs):
        try:
            max_steps = int(getattr(state, "max_steps", 0) or 0)
            self._final_step = max_steps if max_steps > 0 else None
        except (TypeError, ValueError):
            self._final_step = None
        try:
            self.uploader.ensure_run()
        except Exception as e:
            print(f"[ckpt] WARNING: could not init W&B run: {type(e).__name__}: {e}")

    def on_save(self, args, state, control, **kwargs):
        ckpt = Path(args.output_dir) / f"checkpoint-{state.global_step}"
        if not ckpt.is_dir():
            return
        # Tag the last save with `final` up front. Waiting for on_train_end to
        # re-enqueue the same step raced the in-flight upload and lost it.
        is_final = state.global_step == self._final_step
        aliases = ["final"] if is_final else None
        try:
            if self.uploader.enqueue(ckpt, state.global_step, aliases=aliases):
                if is_final:
                    self._final_enqueued = True
        except Exception as e:
            print(f"[ckpt] WARNING: could not stage step {state.global_step}: "
                  f"{type(e).__name__}: {e}")

    def on_train_end(self, args, state, control, **kwargs):
        try:
            latest = resolve_checkpoint(args.output_dir)
            step = checkpoint_step(latest) or state.global_step
            # Usually the final step was already saved (and tagged) above.
            if not (self._final_enqueued and step == self._final_step):
                self.uploader.enqueue(latest, step, aliases=["final"])
        except SystemExit:
            pass
        except Exception as e:
            print(f"[ckpt] WARNING: final upload skipped: {type(e).__name__}: {e}")
        self.uploader.flush()
