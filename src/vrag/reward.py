"""GRPO reward: differential functional correctness.

Reward is 1.0 for a functionally correct module, 0.0 otherwise. A shaped
variant (compile-only / mismatch partial credit) exists purely as an ablation.

Two properties matter for stability:
  * identical rollouts are memoised (early training repeats a lot)
  * simulation runs in a thread pool, overlapping CPU work with generation
"""
from __future__ import annotations

import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

from .prompts import THINK_CLOSE, THINK_OPEN
from .sandbox import run_differential
from .tbgen import build_tb, namespace

FENCE = re.compile(r"```(?:verilog|systemverilog|sv)?\s*\n(.*?)```", re.S)
ANSWER = re.compile(r"<answer>(.*?)</answer>", re.S)

SHAPED = {
    "pass": 1.0,
    "functional_fail": 0.2,
    "timeout": 0.1,
    "all_x": 0.1,
    "sim_error": 0.1,
    "compile_error": 0.0,
}


def extract(completion) -> str:
    if isinstance(completion, list):  # conversational completion
        completion = completion[-1].get("content", "")
    # CoT completions put scratch code in the reasoning block. Score the
    # <answer> block, never the first fence, or the reward grades the draft.
    m = ANSWER.search(completion)
    if m:
        body = m.group(1)
    elif THINK_CLOSE in completion:
        # Missing <answer> tags but reasoning finished: grade what follows it.
        body = completion.rsplit(THINK_CLOSE, 1)[1]
    elif "<answer" in completion or THINK_OPEN in completion:
        # Truncated CoT: there is no answer yet, and the reasoning draft must
        # not earn a reward. Same contract the SFT target trains.
        return ""
    else:
        body = completion
    f = FENCE.search(body)
    return (f.group(1) if f else body).strip()


def score_detail(meta: dict, golden: str, code: str, shaped: bool = False) -> tuple[str, float]:
    """Return (sandbox_status, reward). Used by the RL pilot for diagnostics."""
    gold, tops_g = namespace(golden, "gold_")
    dut, tops_d = namespace(code, "dut_")
    if not tops_d or not tops_g:
        return "no_module", 0.0
    tb = build_tb(meta, tops_g[0], tops_d[0])
    res = run_differential({"tb.v": tb, "gold.v": gold, "dut.v": dut})
    return res.status, (SHAPED[res.status] if shaped else (1.0 if res.ok else 0.0))


def score_one(meta: dict, golden: str, code: str, shaped: bool = False) -> float:
    return score_detail(meta, golden, code, shaped)[1]


def make_reward(meta_by_id: dict | None = None, workers: int = 4, shaped: bool = False):
    """Return a TRL-compatible reward function.

    `task_id`, `meta` and `golden` arrive as dataset columns, which requires
    remove_unused_columns=False in GRPOConfig. meta_by_id is a fallback for
    callers that pass a bare dataset without those columns.
    """

    @lru_cache(maxsize=16384)
    def cached(task_id: str, sha: str, code: str, payload: str) -> float:
        p = json.loads(payload)
        return score_one(p["meta"], p["golden"], code, shaped)

    def reward_fn(prompts=None, completions=None, task_id=None, meta=None, golden=None, **kw):
        completions = completions or []
        codes = [extract(c) for c in completions]
        ids = task_id or [None] * len(codes)

        def one(i: int) -> float:
            if meta is not None:
                m = json.loads(meta[i]) if isinstance(meta[i], str) else meta[i]
                g = golden[i] if golden is not None else meta_by_id[ids[i]]["golden"]
            else:
                ref = meta_by_id[ids[i]]
                m, g = ref["meta"], ref["golden"]
            payload = json.dumps({"meta": m, "golden": g}, sort_keys=True)
            sha = hashlib.sha1(codes[i].encode()).hexdigest()
            return cached(str(ids[i]), sha, codes[i], payload)

        with ThreadPoolExecutor(max_workers=workers) as ex:
            return list(ex.map(one, range(len(codes))))

    return reward_fn
