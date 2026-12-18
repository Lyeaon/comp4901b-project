"""Prompt-contract tests (no model, no GPU)."""
import pytest

from vrag.prompts import (
    SYSTEM_COT,
    SYSTEM_SFT,
    build_prompt,
    build_prompt_for_format,
    prompt_hash,
    system_for,
)


def test_system_prompts_encode_different_contracts():
    assert "No explanations" in SYSTEM_SFT
    assert "reasoning" in SYSTEM_SFT
    assert " thinking" in SYSTEM_COT and "<answer>" in SYSTEM_COT
    assert SYSTEM_COT.startswith("You are a helpful assistant.")


def test_build_prompt_uses_selected_system():
    a = build_prompt("spec")
    b = build_prompt("spec", system=SYSTEM_COT)
    assert a[0]["content"] == SYSTEM_SFT
    assert b[0]["content"] == SYSTEM_COT
    assert a[1]["content"] == b[1]["content"] == "spec"


def test_build_prompt_for_format_selects_cot_system():
    assert build_prompt_for_format("spec", "cot")[0]["content"] == SYSTEM_COT


def test_context_slot_is_identical_across_formats():
    # Only the system prompt may change between arms; otherwise the RAG
    # comparison measures a prompt mismatch.
    ctx = "Reference doc"
    a = build_prompt("spec", ctx)
    b = build_prompt("spec", ctx, system=SYSTEM_COT)
    assert a[1]["content"] == b[1]["content"]


def test_prompt_hash_distinguishes_formats():
    assert prompt_hash(build_prompt("x")) != prompt_hash(
        build_prompt("x", system=SYSTEM_COT)
    )


def test_system_for_rejects_unknown():
    with pytest.raises(ValueError):
        system_for("nope")
