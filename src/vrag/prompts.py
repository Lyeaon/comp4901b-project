"""Single source of truth for prompts.

Train and eval MUST use the same system prompt and the same context slot,
otherwise the SFT/RAG comparison measures prompt mismatch instead of retrieval.

Two prompt formats are supported:

``code``
    ``SYSTEM_SFT``: output the module only, no reasoning. This is the original
    code-only arm and is what ``SYSTEM_SFT`` means everywhere else in the repo.
    It is intentionally a debugging / ablation path, not the main proposal-level
    condition, and it should not be reported as a primary result.

``cot``
    ``SYSTEM_COT``: the upstream CodeV-R1 system prompt. It asks the model to
    emit `` thinking...</think><answer>```verilog ...```</answer>``. The eval
    harness still scores only the extracted code, but the generation budget
    must cover the reasoning tokens (see WORK.md §5.2).

`build_prompt` selects the format explicitly; there is no implicit default
switch, because a train/eval mismatch would silently invalidate the comparison.
"""
from __future__ import annotations

import hashlib
import json

# Built by concatenation so the literal reasoning tags do not get mistaken for
# markup when this file is edited or copied through an XML-ish channel.
THINK_OPEN = "<" + "think" + ">"
THINK_CLOSE = "<" + "/" + "think" + ">"
ANSWER_OPEN = "<" + "answer" + ">"
ANSWER_CLOSE = "<" + "/" + "answer" + ">"

SYSTEM_SFT = (
    "You are a Verilog RTL engineer. Given a module specification, output ONLY "
    "the Verilog module in a single ```verilog code block. "
    "No explanations, no reasoning, no testbench."
)

# Verbatim upstream CodeV-R1 system prompt (data/codev_r1/codev_r1_sft.jsonl,
# field `system`). The \u00a0 is a non-breaking space in the original; keep it so
# the prompt hash matches the training data exactly.
SYSTEM_COT = (
    "You are a helpful assistant. The assistant first thinks about the reasoning "
    "process in the mind and then provides the user with the answer. The reasoning "
    "process and answer are enclosed within  thinking </think> and<answer> </answer> "
    "tags, respectively, i.e.,  thinking reasoning process here </think><answer> "
    "answer here </answer>. \u00a0Now the user asks you to write verilog code. After "
    "thinking, when you finally reach a conclusion, enclose the final verilog code "
    "in ```verilog ``` within <answer> </answer> tags. i.e., <answer> ```verilog\n "
    "module top_module(in, out, ...) ... ``` </answer>.\n"
)

PROMPTS = {"code": SYSTEM_SFT, "cot": SYSTEM_COT}

# VerilogEval v2 spec-to-rtl prompt is used verbatim (see eval_verilogeval.py);
# the harness template is fixed across conditions and only the context slot varies.

CONTEXT_HEADER = "Reference documentation (may or may not be relevant):"


def system_for(fmt: str = "code") -> str:
    """Return the system prompt for ``fmt`` (``code`` or ``cot``)."""
    try:
        return PROMPTS[fmt]
    except KeyError:
        raise ValueError(f"unknown prompt format {fmt!r}; choose from {sorted(PROMPTS)}") from None


def build_prompt(
    spec: str,
    context: str | None = None,
    system: str = SYSTEM_SFT,
) -> list[dict]:
    """Chat messages for one condition.

    context=None -> no-context condition.
    context=""   -> explicit empty slot (never used; keeps RAG/random symmetric).
    system       -> SYSTEM_SFT (code-only) or SYSTEM_COT (reasoning arm).
    """
    if context is None:
        user = spec
    else:
        user = f"{CONTEXT_HEADER}\n{context}\n\n---\n\n{spec}"
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def build_prompt_for_format(
    spec: str,
    prompt_format: str,
    context: str | None = None,
) -> list[dict]:
    """Build a prompt with the system contract selected by its named format."""
    return build_prompt(spec, context=context, system=system_for(prompt_format))


def prompt_hash(messages: list[dict]) -> str:
    blob = json.dumps(messages, sort_keys=True, ensure_ascii=False).encode()
    return hashlib.sha1(blob).hexdigest()[:16]


def as_messages(raw) -> list[dict]:
    """Normalise a parquet/json `messages` cell into a list of plain dicts.

    `pd.read_parquet` returns the struct column as a numpy array of dicts, which
    transformers 5.x rejects in `apply_chat_template` ("should be dicts ... got
    '<'"). Some writers store the cell as a JSON string instead. Both forms are
    handled here so the trainers and the smoke test share one code path.
    """
    if isinstance(raw, str):
        raw = json.loads(raw)
    return [dict(m) for m in raw]
