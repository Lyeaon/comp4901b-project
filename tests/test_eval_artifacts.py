"""Pure helpers + W&B plumbing for evaluation prediction snapshots."""
import json
import shutil
import sys
import types

import pytest

from vrag import eval_artifacts as ea


def _pred(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return path


ROW = {"problem_id": "P1", "condition": "none", "status": "pass"}


def test_count_ignores_partial_tail(tmp_path):
    p = tmp_path / ea.PRED
    p.write_text(json.dumps(ROW) + "\n" + '{"problem_id": "P2", "cond',
                 encoding="utf-8")
    assert ea.count_predictions(p) == 1
    assert ea.count_predictions(tmp_path / "missing.jsonl") == 0


def test_merge_is_keyed_and_local_wins(tmp_path):
    dest = _pred(tmp_path / "local" / ea.PRED, [
        {"problem_id": "P1", "condition": "none", "status": "fail"},
        {"problem_id": "P3", "condition": "none", "status": "pass"},
    ])
    incoming = _pred(tmp_path / "remote" / ea.PRED, [
        {"problem_id": "P1", "condition": "none", "status": "pass"},
        {"problem_id": "P2", "condition": "rag", "status": "fail"},
    ])
    stats = ea.merge_predictions(dest, incoming)
    assert stats == {"local": 2, "remote": 2, "merged": 3, "added": 1}
    rows = {(r["problem_id"], r["condition"]): r for r in ea._rows(dest)}
    assert rows[("P1", "none")]["status"] == "fail"   # local wins
    assert rows[("P2", "rag")]["status"] == "fail"
    assert len(ea._rows(dest)) == 3


def test_merge_handles_missing_dest(tmp_path):
    incoming = _pred(tmp_path / "remote" / ea.PRED, [ROW])
    dest = tmp_path / "new" / ea.PRED
    stats = ea.merge_predictions(dest, incoming)
    assert stats["merged"] == 1 and ea.count_predictions(dest) == 1


def test_expected_for_prefers_progress_then_metrics(tmp_path):
    assert ea.expected_for(tmp_path) is None
    (tmp_path / ea.METRICS).write_text(json.dumps({
        "n_problems": 2,
        "conditions": {"none": {}, "rag": {}, "random": {}},
    }), encoding="utf-8")
    assert ea.expected_for(tmp_path) == 6
    (tmp_path / ea.PROGRESS).write_text(json.dumps({"expected": 9}),
                                       encoding="utf-8")
    assert ea.expected_for(tmp_path) == 9


def test_partial_from_rows_and_aliases():
    rows = [
        {"condition": "none", "status": "pass"},
        {"condition": "none", "status": "compile_error"},
        {"condition": "rag", "status": "pass"},
    ]
    part = ea.partial_from_rows(rows)
    assert part["none"] == {"n": 2, "pass": 1, "pass@1": 0.5}
    assert ea._aliases(2, 4) == ["latest", "step-2"]
    assert ea._aliases(4, 4) == ["latest", "step-4", "final"]
    assert ea._aliases(4, 4, ["custom"]) == ["latest", "step-4", "final", "custom"]


def test_write_progress_payload(tmp_path):
    payload = ea.write_progress(
        tmp_path, label="base", model="m", prompt_format="code", max_tokens=1024,
        conditions=["none", "rag"], n_done=3, expected=6, complete=False,
        partial={"none": {"n": 3, "pass": 1, "pass@1": 1 / 3}}, note="n",
    )
    assert payload["n_done"] == 3 and payload["note"] == "n"
    on_disk = json.loads((tmp_path / ea.PROGRESS).read_text(encoding="utf-8"))
    assert on_disk == payload


# --- W&B push/pull with a fake client ----------------------------------------

class FakeArtifact:
    def __init__(self, name, type, description=None, metadata=None):
        self.name, self.type, self.metadata = name, type, metadata or {}
        self.files = []

    def add_file(self, path, name=None):
        self.files.append(name)


class FakeRun:
    def __init__(self, kwargs):
        self.kwargs = kwargs
        self.artifacts = []
        self.finished = False

    def log_artifact(self, art, aliases=None):
        self.artifacts.append((art, list(aliases or [])))
        return types.SimpleNamespace(wait=lambda: None, version="v0",
                                     digest="d0")

    def finish(self):
        self.finished = True


class FakeRemoteArtifact:
    def __init__(self, src):
        self.src = src

    def download(self, root):
        shutil.copytree(self.src, root, dirs_exist_ok=True)
        return root


class FakeApi:
    def __init__(self, remote=None):
        self.remote = remote

    def artifact(self, name):
        if self.remote is None:
            raise ValueError("artifact not found")
        return FakeRemoteArtifact(self.remote)


def _install(monkeypatch, api=None):
    runs = []

    def init(**kwargs):
        run = FakeRun(kwargs)
        runs.append(run)
        return run

    monkeypatch.setitem(sys.modules, "wandb", types.SimpleNamespace(
        init=init, Artifact=FakeArtifact,
        Api=lambda overrides=None: api or FakeApi()))
    return runs


def test_push_uploads_snapshot_and_progress(tmp_path, monkeypatch):
    runs = _install(monkeypatch)
    run_dir = tmp_path / "base"
    _pred(run_dir / ea.PRED, [ROW, {"problem_id": "P2", "condition": "none",
                                    "status": "fail"}])
    (run_dir / ea.METRICS).write_text(json.dumps({
        "model": "base:m", "prompt_format": "code", "n_problems": 1,
        "conditions": {"none": {}, "rag": {}},
    }), encoding="utf-8")

    out = ea.push("base", run_dir, run_id="flx7amz9", max_tokens=1024)
    assert out["n_done"] == 2 and out["expected"] == 2
    assert out["aliases"] == ["latest", "step-2", "final"]
    art, aliases = runs[0].artifacts[0]
    assert art.name == "eval-base-preds"
    assert art.metadata["max_tokens"] == 1024
    assert set(art.files) == {ea.PRED, ea.METRICS, ea.PROGRESS}
    assert runs[0].kwargs["id"] == "flx7amz9"
    assert runs[0].kwargs["resume"] == "allow"
    assert runs[0].finished is True


def test_push_falls_back_when_resume_fails(tmp_path, monkeypatch):
    calls = []

    def init(**kwargs):
        calls.append(kwargs)
        if "id" in kwargs:
            raise RuntimeError("cannot resume finished run")
        return FakeRun(kwargs)

    monkeypatch.setitem(sys.modules, "wandb", types.SimpleNamespace(
        init=init, Artifact=FakeArtifact, Api=lambda overrides=None: FakeApi()))
    run_dir = tmp_path / "base"
    _pred(run_dir / ea.PRED, [ROW])
    ea.push("base", run_dir, run_id="dead", expected=1)
    assert len(calls) == 2 and "id" not in calls[1]


def test_pull_merges_and_respects_budget(tmp_path, monkeypatch):
    remote = tmp_path / "remote"
    _pred(remote / ea.PRED, [ROW, {"problem_id": "P2", "condition": "rag",
                                   "status": "fail"}])
    (remote / ea.PROGRESS).write_text(json.dumps({
        "prompt_format": "code", "max_tokens": 1024, "n_done": 2,
    }), encoding="utf-8")
    _install(monkeypatch, api=FakeApi(remote))

    dest = _pred(tmp_path / "dest" / ea.PRED, [
        {"problem_id": "P1", "condition": "none", "status": "fail"},
    ])
    stats = ea.pull("base", dest.parent, prompt_format="code", max_tokens=1024)
    assert stats["merged"] == 2
    rows = {(r["problem_id"], r["condition"]): r for r in ea._rows(dest)}
    assert rows[("P1", "none")]["status"] == "fail"

    # a different generation budget must not be mixed in
    before = dest.read_text(encoding="utf-8")
    assert ea.pull("base", dest.parent, prompt_format="code", max_tokens=2048) is None
    assert dest.read_text(encoding="utf-8") == before


def test_pull_without_artifact_returns_none(tmp_path, monkeypatch):
    _install(monkeypatch, api=FakeApi(None))
    assert ea.pull("base", tmp_path / "dest") is None
