"""Eval resume tests: a killed run must not restart from zero."""
import json

import vrag.eval_verilogeval as ev
from vrag.sandbox import PASS, SimResult


def _fake_problem(pid):
    return {"id": pid, "stem": pid, "prompt": "make a buffer", "test": "", "ref": ""}


def _fake_gen(messages):
    return "```verilog\nmodule TopModule; endmodule\n```"


def _patch(monkeypatch, problems):
    monkeypatch.setattr(ev, "load_problems", lambda limit=None: problems[:limit])
    monkeypatch.setattr(ev, "chunk_files", lambda: [])
    monkeypatch.setattr(ev, "run_verilogeval", lambda files, **kw: SimResult(PASS, ""))


def test_resume_skips_completed_predictions(tmp_path, monkeypatch):
    _patch(monkeypatch, [_fake_problem("P1"), _fake_problem("P2")])
    out = tmp_path / "run"

    m1 = ev.evaluate(_fake_gen, conditions=("none",), limit=2, out_dir=out)
    assert m1["conditions"]["none"]["n"] == 2
    assert len((out / "predictions.jsonl").read_text().splitlines()) == 2

    m2 = ev.evaluate(_fake_gen, conditions=("none",), limit=2, out_dir=out)
    assert m2["conditions"]["none"]["n"] == 2
    assert m2["conditions"]["none"]["pass"] == 2
    assert len((out / "predictions.jsonl").read_text().splitlines()) == 2


def test_resume_tolerates_truncated_last_line(tmp_path, monkeypatch):
    _patch(monkeypatch, [_fake_problem("P1"), _fake_problem("P2")])
    out = tmp_path / "run"
    out.mkdir()
    (out / "predictions.jsonl").write_text(
        json.dumps({"problem_id": "P1", "condition": "none", "status": "pass"}) + "\n"
        + '{"problem_id": "P2", "condi'  # killed mid-write
    )

    m = ev.evaluate(_fake_gen, conditions=("none",), limit=2, out_dir=out)
    assert m["conditions"]["none"]["n"] == 2
    lines = [l for l in (out / "predictions.jsonl").read_text().splitlines() if l.strip()]
    assert len(lines) == 2  # the truncated fragment was dropped, P2 appended


def test_fresh_ignores_existing(tmp_path, monkeypatch):
    _patch(monkeypatch, [_fake_problem("P1")])
    out = tmp_path / "run"
    out.mkdir()
    (out / "predictions.jsonl").write_text(
        json.dumps({"problem_id": "P1", "condition": "none", "status": "pass"}) + "\n"
    )
    m = ev.evaluate(_fake_gen, conditions=("none",), limit=1, out_dir=out, resume=False)
    assert m["conditions"]["none"]["n"] == 1
    assert len((out / "predictions.jsonl").read_text().splitlines()) == 1
