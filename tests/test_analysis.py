"""Statistics tests for the paired analysis (no iverilog, no GPU)."""
import json
import math
from collections import OrderedDict

from vrag.analysis import (
    analyse,
    load_categories,
    load_diagnostics,
    mcnemar_exact,
    paired_bootstrap,
    wilson,
)


def _mk(n, passed):
    return {f"P{i:03d}": (i < passed) for i in range(n)}


def test_wilson_bounds():
    lo, hi = wilson(0, 100)
    assert lo == 0.0 and 0 < hi < 0.05
    lo, hi = wilson(100, 100)
    assert math.isclose(hi, 1.0) and 0.95 < lo < 1.0


def test_bootstrap_identical_is_zero():
    a = _mk(100, 40)
    r = paired_bootstrap(a, dict(a), n_boot=200, seed=1)
    assert r["delta"] == 0.0
    assert r["lo"] == 0.0 and r["hi"] == 0.0


def test_bootstrap_detects_known_delta():
    a = _mk(100, 50)          # 50 pass
    b = _mk(100, 40)          # 40 pass
    r = paired_bootstrap(a, b, n_boot=500, seed=2)
    assert abs(r["delta"] - 0.10) < 1e-9
    assert r["lo"] <= r["delta"] <= r["hi"]
    assert r["n"] == 100


def test_mcnemar_exact_matches_binomial():
    a = _mk(100, 60)
    b = _mk(100, 50)
    r = mcnemar_exact(a, b)
    # 10 tasks flip pass -> fail, none the other way
    assert r["b10"] == 10 and r["b01"] == 0
    expected = 2 * (0.5 ** 10)
    assert math.isclose(r["p_exact"], expected, rel_tol=1e-9)


def test_mcnemar_no_discordance_is_one():
    a = _mk(50, 20)
    assert mcnemar_exact(a, dict(a))["p_exact"] == 1.0


def test_load_diagnostics_aggregates_truncation_and_tokens(tmp_path):
    rows = [
        {"problem_id": "P001", "condition": "none", "status": "pass",
         "truncated": False, "has_answer": True,
         "reasoning_tokens": 100, "answer_tokens": 50},
        {"problem_id": "P002", "condition": "none", "status": "no_code",
         "truncated": True, "has_answer": False,
         "reasoning_tokens": 900, "answer_tokens": 0},
    ]
    (tmp_path / "predictions.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n"
    )
    d = load_diagnostics(tmp_path)["none"]
    assert d["n"] == 2
    assert d["truncated"] == 1 and d["no_code"] == 1
    assert d["has_answer"] == 1
    assert d["truncated_rate"] == 0.5
    assert d["reasoning_tokens_mean"] == 500.0
    assert d["answer_tokens_mean"] == 25.0


def test_analyse_separates_format_and_rl_contrasts():
    ids = sorted(load_categories())[:10]
    assert len(ids) == 10

    def run(passed):
        return {
            cond: {i: ("pass" if i in passed else "functional_fail") for i in ids}
            for cond in ("none", "rag", "random")
        }

    runs = OrderedDict([
        ("base", run(set())),
        ("sft", run(set(ids[:4]))),
        ("sft_cot", run(set(ids[:5]))),
        ("sft_grpo", run(set(ids[:6]))),
        ("sft_rl", run(set(ids[:6]))),
    ])
    res = analyse(runs, set(), "rag", 200, 0)
    names = [c["name"] for c in res["comparisons"]]
    assert "format:sft_cot-sft @ none" in names
    assert "rl:sft_grpo-sft_cot @ none" in names
    assert "rl:sft_rl-sft @ none" in names
    assert not any("sft_rl-sft_cot" in n for n in names)

