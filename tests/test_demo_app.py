from pathlib import Path

from vrag.demo_app import (
    code_panel_text,
    example_ids,
    load_example,
    retrieved_context,
    syntax_check,
)


def test_demo_examples_exist():
    ids = example_ids()
    assert ids
    spec, status = load_example(ids[0])
    assert spec.strip()
    assert "testbench" in status.lower()


def test_demo_syntax_check_accepts_simple_module():
    status = syntax_check(
        "module and2(input a, input b, output y); assign y = a & b; endmodule"
    )
    assert status.startswith("PASS:")


def test_demo_syntax_check_rejects_malformed_module():
    status = syntax_check("module broken(input a, output y); assign y = ;")
    assert status.startswith("COMPILE_ERROR:")


def test_demo_rag_returns_attributed_chunks():
    context, hits = retrieved_context("2-input AND gate", k=3)
    assert context
    assert hits
    assert all(hit["source_url"].startswith("https://") for hit in hits)


def test_demo_code_panel_extracts_answer_during_stream():
    completion = (
        "<think>reasoning</think>\n"
        "<answer>\n```verilog\n"
        "module and2(input a, input b, output y);"
        " assign y = a & b; endmodule\n```\n</answer>"
    )
    code = code_panel_text(completion)
    assert "module and2" in code
    assert "assign y = a & b;" in code
