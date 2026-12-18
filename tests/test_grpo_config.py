import yaml

from vrag.config import load
from vrag.paths import ROOT
from vrag.prompts import SYSTEM_COT, build_prompt_for_format
from vrag.reward import extract


def test_proposal_grpo_config_starts_from_cot_and_matches_eval_budget():
    config = load(ROOT / "configs" / "grpo_kaggle.yaml")
    matrix = yaml.safe_load((ROOT / "configs" / "eval_matrix.yaml").read_text())

    assert config.sft_model == "runs/sft_cot/merged"
    assert config.prompt_format == "cot"
    assert config.out == "runs/grpo_cot"
    model = matrix["models"]["sft_grpo"]
    assert model["model"] == f"{config.out}/merged"
    assert model["prompt_format"] == config.prompt_format
    assert config.max_completion_len == model["max_tokens"]
    assert config.max_seq >= config.max_prompt_len + config.max_completion_len


def test_grpo_cot_prompt_and_reward_extraction_keep_the_answer_code():
    prompt = build_prompt_for_format("write a module", "cot")
    code = "module top_module(input a, output y); assign y = a; endmodule"
    completion = (
        "<think>Reasoning here.</think><answer>\n```verilog\n"
        + code
        + "\n```\n</answer>"
    )

    assert prompt[0]["content"] == SYSTEM_COT
    assert extract(completion) == code


def test_reward_extract_ignores_a_scratch_fence_inside_think():
    from vrag.reward import THINK_CLOSE, THINK_OPEN

    scratch = "module draft(input a, output y); assign y = 1'b0; endmodule"
    final = "module top_module(input a, output y); assign y = a; endmodule"
    completion = (
        THINK_OPEN + "\n```verilog\n"
        + scratch
        + "\n```\n" + THINK_CLOSE + "<answer>\n```verilog\n"
        + final
        + "\n```\n</answer>"
    )
    assert extract(completion) == final


def test_reward_extract_does_not_grade_truncated_reasoning():
    from vrag.reward import THINK_CLOSE, THINK_OPEN

    scratch = "module draft(input a, output y); assign y = 1'b0; endmodule"
    completion = (THINK_OPEN + "\n```verilog\n" + scratch
                  + "\n```\nstill reasoning")
    assert extract(completion) == ""
    # a missing <answer> tag but a finished reasoning block still grades the tail
    assert extract(completion + THINK_CLOSE + "\n```verilog\n"
                   + scratch + "\n```") == scratch


def test_reward_extract_keeps_plain_code_unchanged():
    code = "module top_module; endmodule"
    assert extract(code) == code
    assert extract([{"role": "assistant", "content": code}]) == code
