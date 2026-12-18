"""Contamination audit: report-only overlap between training data and VerilogEval.

The audit must never drop or rewrite rows (the SFT corpus is a subset of the
CodeV-R1 release and has to stay comparable), so these tests pin the scoring
maths and the shape of the report, not any filtering behaviour.
"""
import json

import pandas as pd
import pytest

from vrag.data.audit import (
    audit_rows,
    build_index,
    grpo_rows,
    match,
    normalize,
    shingles,
    sft_rows,
    write_markdown,
)


def test_normalize_lowercases_and_collapses_punctuation():
    assert normalize("Module Foo(input A);") == "module foo input a"
    assert normalize("  A_B\t-- C  ") == "a b c"
    assert normalize("") == ""


def test_shingles_are_word_ngrams():
    text = "the quick brown fox jumps over the lazy dog"
    got = shingles(text, 3)
    assert "the quick brown" in got
    assert len(got) == 7


def test_shingles_short_text_is_one_gram():
    assert shingles("short text", 8) == {"short text"}
    assert shingles("", 8) == set()


def test_index_and_match_containment_maths():
    docs = [
        {"id": "P1", "prompt": "a b c d e f g h i j"},
        {"id": "P2", "prompt": "totally different words here and there"},
    ]
    index, sizes = build_index(docs, "prompt", 3)
    # identical text -> containment 1.0
    m = match("a b c d e f g h i j", index, sizes, 3)
    assert m["P1"]["containment"] == pytest.approx(1.0)
    assert m["P1"]["jaccard"] == pytest.approx(1.0)
    # six of the eight eval shingles, plus two new ones
    m = match("a b c d e f g h x y", index, sizes, 3)
    assert m["P1"]["containment"] == pytest.approx(6 / 8)
    assert m["P1"]["jaccard"] == pytest.approx(6 / 10)
    assert m["P1"]["jaccard"] < m["P1"]["containment"]


def test_match_is_symmetric_jaccard_and_one_sided_containment():
    docs = [{"id": "P1", "prompt": "a b c d e f g h"}]
    index, sizes = build_index(docs, "prompt", 2)
    m = match("a b c d e f g h i j k l", index, sizes, 2)
    # eval doc is fully contained in the training doc
    assert m["P1"]["containment"] == pytest.approx(1.0)
    assert m["P1"]["jaccard"] == pytest.approx(7 / 11)


def test_match_returns_empty_without_shingles():
    index, sizes = build_index([{"id": "P1", "prompt": "a b c"}], "prompt", 2)
    assert match("", index, sizes, 2) == {}


def test_audit_rows_flags_threshold_and_keeps_top():
    docs = [{"id": "P1", "prompt": "a b c d e f g h i j"}]
    index, sizes = build_index(docs, "prompt", 3)
    rows = [
        {"key": 0, "text": "a b c d e f g h i j"},   # containment 1.0
        {"key": 1, "text": "a b c d e f g h"},       # 0.75, containment only
        {"key": 2, "text": "unrelated words entirely"},  # 0.0
    ]
    out = audit_rows(rows, index, sizes, 3, threshold=0.8, top_k=2)
    assert out["rows"] == 3
    assert out["flagged_ge_threshold"] == 1
    assert out["rows_containment_only"] == 1
    assert out["max_containment"] == pytest.approx(1.0)
    assert [r["key"] for r in out["top"]] == [0, 1]
    assert [r["flagged"] for r in out["top"]] == [True, False]
    assert out["per_problem"]["P1"]["rows_ge_threshold"] == 1


def test_short_ref_containment_does_not_flag_without_jaccard():
    """The mux2to1 trap: most of a 9-shingle ref matches, Jaccard stays low."""
    docs = [{"id": "Prob022", "prompt": "a b c d e f g h i j"}]
    index, sizes = build_index(docs, "prompt", 3)
    filler = " ".join(f"z{i}" for i in range(20))
    text = f"a b c d e f g h i j {filler}"
    out = audit_rows([{"key": 1, "text": text}], index, sizes, 3, threshold=0.7, min_jaccard=0.5)
    assert out["max_containment"] >= 0.7
    assert out["flagged_ge_threshold"] == 0
    assert out["rows_containment_only"] == 1
    assert out["per_problem"]["Prob022"]["short_doc"] is True


def test_audit_rows_counts_exact_matches_without_dropping():
    docs = [{"id": "P1", "prompt": "a b c"}]
    index, sizes = build_index(docs, "prompt", 2)
    rows = [{"key": 7, "text": "a b c", "exact": True}]
    out = audit_rows(rows, index, sizes, 2, threshold=0.8)
    assert out["exact_matches"] == 1
    assert out["rows"] == 1  # still counted, never removed


def test_sft_rows_extracts_prompt_and_code(tmp_path):
    p = tmp_path / "sft.parquet"
    pd.DataFrame(
        [
            {
                "messages": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "make a buffer"},
                    {
                        "role": "assistant",
                        "content": "```verilog\nmodule b(input a, output y);\nassign y=a;\nendmodule\n```",
                    },
                ],
                "n_tokens": 10,
                "src_index": 42,
            }
        ]
    ).to_parquet(p, index=False)

    prompts, codes = sft_rows(p)
    assert prompts == [{"key": 42, "text": "make a buffer"}]
    assert codes[0]["key"] == 42
    assert "module b" in codes[0]["text"]


def test_grpo_rows_uses_task_id_and_golden(tmp_path):
    p = tmp_path / "grpo.parquet"
    pd.DataFrame(
        [{"task_id": "t1", "spec": "spec text", "meta": "{}", "golden": "module g; endmodule", "gate": "ok"}]
    ).to_parquet(p, index=False)
    prompts, codes = grpo_rows(p)
    assert prompts == [{"key": "t1", "text": "spec text"}]
    assert codes == [{"key": "t1", "text": "module g; endmodule"}]


def test_report_json_and_markdown_are_written(tmp_path):
    report = {
        "generated_at": "2026-11-13T00:00:00",
        "note": "report only",
        "config": {"n": 8, "threshold": 0.8, "eval_prompts": 156, "eval_refs": 156, "top": 1},
        "sources": {
            "data/sft.parquet": {
                "kind": "sft",
                "rows": 2,
                "prompt": {
                    "rows": 2, "rows_with_shared_shingle": 1, "exact_matches": 0,
                    "flagged_ge_threshold": 1, "max_containment": 0.91,
                    "max_jaccard": 0.4,
                    "top": [{"key": 0, "problem": "Prob001", "containment": 0.91,
                             "jaccard": 0.4, "shared": 10}],
                    "per_problem": {"Prob001": {"max_containment": 0.91,
                                                "rows_ge_threshold": 1}},
                },
                "code": {
                    "rows": 2, "rows_with_shared_shingle": 0, "exact_matches": 0,
                    "flagged_ge_threshold": 0, "max_containment": 0.0,
                    "max_jaccard": 0.0, "top": [], "per_problem": {},
                },
            }
        },
    }
    md = tmp_path / "contamination.md"
    write_markdown(report, md)
    text = md.read_text(encoding="utf-8")
    assert "report only" in text
    assert "data/sft.parquet" in text
    assert "0.910" in text
    assert "Prob001" in text
    assert "never dropped" in text


def test_stats_sidecar_path_and_write(tmp_path):
    from vrag.data.sft_prep import stats_path, write_stats

    out = tmp_path / "sft_code_only.parquet"
    assert stats_path(out).name == "sft_code_only.stats.json"
    p = write_stats(out, {"kind": "sft", "kept": 3})
    assert p.exists()
    assert json.loads(p.read_text(encoding="utf-8"))["kept"] == 3
