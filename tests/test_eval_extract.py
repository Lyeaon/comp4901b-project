"""Completion extraction / diagnostic tests (no model, no iverilog)."""
from vrag.eval_verilogeval import completion_stats, extract_code

RESP = (
    "Reasoning about the interface.\n"
    "<answer>\n"
    "```verilog\n"
    "module m; endmodule\n"
    "```\n"
    "</answer>"
)


def test_extract_code_prefers_answer():
    assert extract_code(RESP) == "module m; endmodule"


def test_extract_code_falls_back_to_first_fence():
    text = "some prose\n```verilog\nmodule m; endmodule\n```\nmore prose"
    assert extract_code(text) == "module m; endmodule"


def test_extract_code_returns_none_without_module():
    assert extract_code("just prose, no code") is None


def test_extract_code_ignores_truncated_reasoning_draft():
    from vrag.prompts import THINK_OPEN

    scratch = "module draft; endmodule"
    text = THINK_OPEN + "\n```verilog\n" + scratch + "\n```\nstill thinking"
    assert extract_code(text) is None


def test_extract_code_grades_tail_when_answer_tags_are_missing():
    from vrag.prompts import THINK_CLOSE, THINK_OPEN

    text = THINK_OPEN + "reasoning" + THINK_CLOSE + \
        "\n```verilog\nmodule m; endmodule\n```"
    assert extract_code(text) == "module m; endmodule"


def test_completion_stats_splits_reasoning_and_answer():
    d = completion_stats(RESP)
    assert d["has_answer"] is True
    assert d["reasoning"].startswith("Reasoning")
    assert "module m" in d["answer"]
    assert d["reasoning_chars"] > 0 and d["answer_chars"] > 0


def test_completion_stats_without_answer_tags():
    d = completion_stats("no tags here")
    assert d["has_answer"] is False
    assert d["answer"] == ""
    assert d["reasoning"] == "no tags here"
