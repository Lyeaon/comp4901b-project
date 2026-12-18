"""W&B run naming + prediction snapshots for the eval matrix (fake wandb).

Each evaluated model gets one `eval-<label>` run. Progress snapshots and the
final artifact live in `eval-<label>-preds`; metrics land in the run summary.
"""
import sys
import types

from vrag import analysis, eval_artifacts as ea
from vrag.eval_artifacts import EvalTracker


class FakeArtifact:
    def __init__(self, name, type, description=None, metadata=None):
        self.name, self.type, self.description = name, type, description
        self.metadata = metadata or {}
        self.files = []

    def add_file(self, path, name=None):
        self.files.append(name)


class FakeRun:
    def __init__(self, init_kwargs=None, fail_upload=False):
        self.init_kwargs = init_kwargs or {}
        self.logged = {}
        self.summary = {}
        self.finished = False
        self.artifacts = []
        self.fail_upload = fail_upload

    def log(self, data, **kwargs):
        self.logged.update(data)

    def log_artifact(self, art, aliases=None):
        if self.fail_upload:
            raise RuntimeError("upload failed")
        self.artifacts.append((art, list(aliases or [])))
        return types.SimpleNamespace(wait=lambda: None, version="v0",
                                     digest="d0")

    def finish(self):
        self.finished = True


def _install(monkeypatch, *, fail_upload=False):
    runs = []

    def init(**kwargs):
        run = FakeRun(kwargs, fail_upload=fail_upload)
        runs.append(run)
        return run

    monkeypatch.setitem(sys.modules, "wandb", types.SimpleNamespace(
        init=init, Artifact=FakeArtifact))
    return runs


METRICS = {
    "model": "base:Qwen/Qwen2.5-Coder-1.5B-Instruct",
    "prompt_format": "code",
    "max_tokens": 1024,
    "n_problems": 2,
    "k": 3,
    "conditions": {
        "none": {"n": 2, "pass": 1, "pass@1": 0.5,
                 "no_code_rate": 0.0, "truncated_rate": 0.0},
        "rag": {"n": 2, "pass": 0, "pass@1": 0.0,
                "no_code_rate": 0.5, "truncated_rate": 0.0},
    },
}

STATS = {
    "none": {"n": 2, "pass": 1},
    "rag": {"n": 0, "pass": 0},
}


def _run_dir(tmp_path):
    run_dir = tmp_path / "base"
    run_dir.mkdir()
    (run_dir / ea.PRED).write_text(
        '{"problem_id": "P1", "condition": "none", "status": "pass"}\n'
        '{"problem_id": "P2", "condition": "none", "status": "fail"}\n',
        encoding="utf-8",
    )
    return run_dir


def test_tracker_start_snapshot_finish(tmp_path, monkeypatch):
    runs = _install(monkeypatch)
    run_dir = _run_dir(tmp_path)
    tracker = EvalTracker(
        "base", model="Qwen/Qwen2.5-Coder-1.5B-Instruct", run_dir=run_dir,
        expected=4, conditions=("none", "rag"), prompt_format="code",
        max_tokens=1024, progress_every=2,
    )
    tracker.start()
    assert len(runs) == 1
    assert runs[0].init_kwargs["name"] == "eval-base"
    assert runs[0].init_kwargs["job_type"] == "eval"
    assert runs[0].init_kwargs["project"] == "group-project"
    assert runs[0].init_kwargs["entity"] == "comp4901b-project"
    assert runs[0].init_kwargs["config"]["max_tokens"] == 1024

    tracker.on_progress(2, STATS)
    art, aliases = runs[0].artifacts[-1]
    assert art.name == "eval-base-preds"
    assert art.type == "eval-predictions"
    assert art.metadata["n_done"] == 2
    assert art.metadata["expected"] == 4
    assert art.metadata["complete"] is False
    assert aliases == ["latest", "step-2"]
    assert set(art.files) == {ea.PRED, ea.PROGRESS}

    tracker.finish(METRICS)
    assert runs[0].finished is True
    assert runs[0].logged["none/pass@1"] == 0.5
    assert runs[0].summary["rag/n"] == 2
    final_art, final_aliases = runs[0].artifacts[-1]
    assert final_art.metadata["complete"] is True
    assert "final" in final_aliases
    assert final_art.metadata["partial"]["none"]["pass@1"] == 0.5


def test_tracker_progress_cadence(tmp_path, monkeypatch):
    runs = _install(monkeypatch)
    tracker = EvalTracker(
        "sft_cot", model="m", run_dir=_run_dir(tmp_path), expected=100,
        conditions=("none",), prompt_format="cot", progress_every=10,
    )
    tracker.start()
    for n in (5, 10, 20, 21, 30):
        tracker.on_progress(n, STATS)
    assert [a[1] for a in runs[0].artifacts] == [
        ["latest", "step-10"], ["latest", "step-20"], ["latest", "step-30"],
    ]
    tracker.close()
    assert runs[0].finished is True


def test_tracker_disabled_is_a_noop(tmp_path, monkeypatch):
    runs = _install(monkeypatch)
    tracker = EvalTracker("base", model="m", run_dir=_run_dir(tmp_path),
                          expected=2, conditions=("none",), enabled=False)
    tracker.start()
    tracker.on_progress(2, STATS)
    tracker.finish(METRICS)
    assert runs == []


def test_tracker_upload_failure_is_a_warning(tmp_path, monkeypatch, capsys):
    runs = _install(monkeypatch, fail_upload=True)
    tracker = EvalTracker("base", model="m", run_dir=_run_dir(tmp_path),
                          expected=2, conditions=("none",), progress_every=1)
    tracker.start()
    tracker.on_progress(1, STATS)  # must not raise
    tracker.finish(METRICS)        # must not raise either
    assert runs[0].finished is True
    assert "WARNING" in capsys.readouterr().out


# --- analysis-main run --------------------------------------------------------

def test_log_analysis_metrics_and_artifact(tmp_path, monkeypatch):
    runs = _install(monkeypatch)
    (tmp_path / "analysis.json").write_text("{}", encoding="utf-8")
    (tmp_path / "analysis.md").write_text("# x\n", encoding="utf-8")
    res = {
        "n_tasks": 155,
        "runs": ["base", "sft_cot"],
        "primary_condition": "rag",
        "excluded": ["Prob099"],
        "cells": {"base/rag": {"pass@1": 0.1}, "sft_cot/rag": {"pass@1": 0.3}},
        "comparisons": [
            {"name": "train:sft_cot-base @ rag", "delta": 0.2,
             "p_bootstrap": 0.01, "p_mcnemar": 0.02},
        ],
    }
    analysis.log_analysis(res, tmp_path, project="group-project")

    run = runs[0]
    assert run.init_kwargs["name"] == "analysis-main"
    assert run.init_kwargs["job_type"] == "analysis"
    assert run.logged["cell/base-rag/pass@1"] == 0.1
    assert run.logged["delta/train-sft-cot-base-rag"] == 0.2
    assert run.logged["p_mcnemar/train-sft-cot-base-rag"] == 0.02
    art, _ = run.artifacts[0]
    assert art.name == "analysis-main"
    assert art.files == ["analysis.json", "analysis.md"]
    assert run.finished is True


def test_slug_strips_punctuation():
    assert analysis._slug("train:sft_cot-base @ rag") == "train-sft-cot-base-rag"
    assert analysis._slug("interaction: rag x (sft-base)") == "interaction-rag-x-sft-base"
