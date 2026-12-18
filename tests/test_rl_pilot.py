"""RL pilot band-selection tests (no model, no GPU)."""
import json

from vrag.rl_pilot import summarise


def _write(tmp_path, rows):
    p = tmp_path / "rollouts.jsonl"
    with open(p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return p


def _task(tid, rewards):
    return [
        {"task_id": tid, "sample": i, "reward": r, "status": "pass" if r else "functional_fail"}
        for i, r in enumerate(rewards)
    ]


def test_band_excludes_all_pass_and_all_fail(tmp_path):
    rows = (
        _task("allfail", [0, 0, 0, 0])
        + _task("allpass", [1, 1, 1, 1])
        + _task("mixed", [0, 1, 0, 1])
    )
    res = summarise(_write(tmp_path, rows), n_expected=4, min_band=1)
    assert res["tasks"] == 3
    assert res["band"] == 1
    assert res["band_tasks"] == ["mixed"]
    assert res["all_fail"] == 1 and res["all_pass"] == 1
    assert res["decision"] == "GO"


def test_abort_when_band_too_small(tmp_path):
    rows = _task("mixed", [0, 1, 0, 1])
    res = summarise(_write(tmp_path, rows), n_expected=4, min_band=30)
    assert res["decision"] == "ABORT"
    assert any("band" in r for r in res["reasons"])


def test_band_std_is_positive_for_mixed_task(tmp_path):
    rows = _task("mixed", [0, 1, 0, 1])
    res = summarise(_write(tmp_path, rows), n_expected=4, min_band=1)
    assert res["band_mean_std"] > 0
    assert 0.0 < res["mean_reward"] < 1.0


def test_generate_refuses_to_mix_prompt_formats(tmp_path, monkeypatch):
    import pytest

    from vrag import rl_pilot

    out = tmp_path / "rollouts.jsonl"
    out.write_text(json.dumps({
        "task_id": "T1", "sample": 0, "reward": 0.0,
        "status": "functional_fail", "prompt_format": "code",
    }) + "\n", encoding="utf-8")

    monkeypatch.setattr(rl_pilot, "load_tasks", lambda path, limit=None: [])
    with pytest.raises(SystemExit, match="refusing to mix"):
        rl_pilot.generate("hf", "m", "train", 2, 1, out, prompt_format="cot")


def test_generate_defaults_budget_by_format(monkeypatch, tmp_path):
    from vrag import rl_pilot

    seen = {}

    class FakeGen:
        def __call__(self, messages):
            return "```verilog\nmodule m; endmodule\n```"

    def fake_gen(backend, model, max_tokens, temperature):
        seen["max_tokens"] = max_tokens
        return FakeGen()

    monkeypatch.setattr(rl_pilot, "_gen", fake_gen)
    monkeypatch.setattr(rl_pilot, "load_tasks", lambda path, limit=None: [])
    rl_pilot.generate("hf", "m", "train", 1, 1, tmp_path / "cot.jsonl",
                      prompt_format="cot")
    assert seen["max_tokens"] == 12288
    rl_pilot.generate("hf", "m", "train", 1, 1, tmp_path / "code.jsonl",
                      prompt_format="code")
    assert seen["max_tokens"] == 512
