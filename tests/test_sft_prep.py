"""SFT target-format tests (no tokenizer, no GPU)."""
import pytest

from vrag.data.sft_prep import extract_code, target_content

RESP = (
    "Thinking about the ports and the mapping.\n"
    "<answer>\n"
    "```verilog\n"
    "module m(input a, output b); assign b = a; endmodule\n"
    "```\n"
    "</answer>"
)


def test_extract_code_prefers_answer_block():
    code = extract_code(RESP)
    assert code.startswith("module m")
    assert "Thinking" not in code


def test_target_content_code_strips_reasoning():
    out = target_content(RESP, "code")
    assert out.startswith("module m")
    assert "Thinking" not in out and "<answer>" not in out


def test_target_content_cot_keeps_reasoning():
    out = target_content(RESP, "cot")
    assert "Thinking" in out
    assert "<answer>" in out and "module m" in out


def test_target_content_rejects_incomplete_module():
    broken = "<answer>```verilog\nmodule m(input a,\n```</answer>"
    assert target_content(broken, "cot") is None


def test_unknown_format_raises():
    with pytest.raises(ValueError):
        target_content(RESP, "nope")
