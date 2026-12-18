"""VerilogEval v2 spec-to-RTL evaluation across retrieval conditions.

Conditions (legacy experiment labels shown in parentheses):
    none   : specification only
    rag    : specification + BM25 context
    random : specification + length-matched random context from the same corpus

The code-only SFT and the current code-only GRPO configuration are
debugging/ablation arms outside proposal scope. The planned CoT-based GRPO arm
is included in the evaluation matrix, pending a compatible training run.

Important: the harness's in-context learning examples are disabled (we use the
raw `*_prompt.txt`), so "none" really is context-free and the only difference
between conditions is the context block.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from pathlib import Path

from .paths import RUNS, SPEC2RTL
from .prompts import THINK_CLOSE, THINK_OPEN, build_prompt, prompt_hash, system_for
from .retrieval import BM25Index, chunk_files, clean_query, join, kb_info, random_context
from .sandbox import run_verilogeval

ANSWER = re.compile(r"<answer>(.*?)</answer>", re.S)
FENCE = re.compile(r"```(?:verilog|systemverilog|sv)?\s*\n(.*?)```", re.S)
HAS_MODULE = re.compile(r"\bmodule\s+\w+[\s\S]*\bendmodule\b")


def extract_code(text: str) -> str | None:
    m = ANSWER.search(text)
    if m:
        body = m.group(1)
    elif THINK_CLOSE in text:
        # No <answer> tags, but reasoning finished: grade the tail.
        body = text.rsplit(THINK_CLOSE, 1)[1]
    elif "<answer" in text or THINK_OPEN in text:
        # Truncated CoT: the code in the reasoning draft is not an answer.
        return None
    else:
        body = text
    f = FENCE.search(body)
    code = (f.group(1) if f else body).strip()
    return code if HAS_MODULE.search(code) else None


def completion_stats(text: str) -> dict:
    """Split a completion into reasoning / answer spans for diagnostics.

    Scoring still uses only `extract_code`; these numbers exist so a CoT arm can
    report how much of the generation budget went to reasoning and whether the
    code was cut off before it started.
    """
    m = ANSWER.search(text or "")
    if m:
        think, answer = text[: m.start()], m.group(1)
    else:
        think, answer = text or "", ""
    return {
        "has_answer": bool(m),
        "reasoning": think,
        "answer": answer,
        "reasoning_chars": len(think),
        "answer_chars": len(answer),
    }


def load_problems(limit: int | None = None) -> list[dict]:
    out = []
    for p in sorted(SPEC2RTL.glob("*_prompt.txt")):
        stem = p.name[: -len("_prompt.txt")]
        test = SPEC2RTL / f"{stem}_test.sv"
        ref = SPEC2RTL / f"{stem}_ref.sv"
        if not test.exists() or not ref.exists():
            continue
        out.append(
            {
                "id": stem.split("_")[0],
                "stem": stem,
                "prompt": p.read_text(encoding="utf-8").strip(),
                "test": test.read_text(encoding="utf-8"),
                "ref": ref.read_text(encoding="utf-8"),
            }
        )
        if limit and len(out) >= limit:
            break
    return out


class LMStudioGen:
    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:1234/v1",
        max_tokens: int = 1024,
        temperature: float = 0.0,
    ):
        from openai import OpenAI

        self.client = OpenAI(base_url=base_url, api_key="lm-studio")
        self.model, self.max_tokens, self.temperature = model, max_tokens, temperature
        self.last_truncated = False

    def __call__(self, messages: list[dict]) -> str:
        r = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            top_p=1.0 if self.temperature == 0.0 else 0.95,
            max_tokens=self.max_tokens,
        )
        choice = r.choices[0]
        self.last_truncated = choice.finish_reason == "length"
        return choice.message.content or ""

    def count_tokens(self, text: str) -> int:
        """LM Studio does not expose its tokenizer; use the repo's char/4 proxy."""
        return max(1, len(text) // 4)


class HFGen:
    def __init__(
        self,
        model_path: str,
        adapter: str | None = None,
        max_new_tokens: int = 1024,
        device: str = "auto",
        temperature: float = 0.0,
    ):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, torch_dtype=torch.float16, device_map=device
        )
        if adapter:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, adapter)
        self.model.eval()
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.last_truncated = False

    def __call__(self, messages: list[dict]) -> str:
        text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        ids = self.tok(text, return_tensors="pt").to(self.model.device)
        with self.torch.no_grad():
            out = self.model.generate(
                **ids,
                max_new_tokens=self.max_new_tokens,
                do_sample=self.temperature > 0,
                temperature=max(self.temperature, 1e-5),
                top_p=0.95,
                pad_token_id=self.tok.eos_token_id,
            )
        gen_ids = out[0][ids["input_ids"].shape[1]:]
        self.last_truncated = int(gen_ids.shape[0]) >= self.max_new_tokens
        return self.tok.decode(gen_ids, skip_special_tokens=True)

    def count_tokens(self, text: str) -> int:
        return len(self.tok(text, add_special_tokens=False)["input_ids"])


def build_contexts(problem: dict, index: BM25Index | None, k: int, token_len, seed: int):
    if index is None:
        return {"none": None, "rag": None, "random": None}
    hits = index.search(clean_query(problem["prompt"]), k=k)
    rag = join(hits)
    target = sum(token_len(h["text"]) for h in hits)
    rnd = random_context(
        index.chunks, {h["id"] for h in hits}, target, token_len, seed=seed, k=k
    )
    return {"none": None, "rag": rag, "random": rnd}


def evaluate(
    gen,
    conditions=("none", "rag", "random"),
    limit: int | None = None,
    k: int = 3,
    out_dir: Path | None = None,
    model_name: str = "unknown",
    timeout: float = 20.0,
    resume: bool = True,
    prompt_format: str = "code",
    max_tokens: int | None = None,
    on_progress=None,
    progress_every: int = 25,
) -> dict:
    """Run one model over the conditions.

    `on_progress(n_done, stats)` is called every `progress_every` new
    predictions (and only when set), which is how `eval_matrix` uploads
    cross-session snapshots to W&B while a long CoT run is still generating.
    """
    problems = load_problems(limit)
    chunks = chunk_files()
    index = BM25Index(chunks) if chunks else None
    token_len = lambda s: max(1, len(s) // 4)
    system = system_for(prompt_format)
    counter = getattr(gen, "count_tokens", lambda s: max(1, len(s) // 4))

    run_dir = Path(out_dir or RUNS / f"eval_{time.strftime('%Y%m%d_%H%M%S')}")
    run_dir.mkdir(parents=True, exist_ok=True)
    pred_path = run_dir / "predictions.jsonl"

    stats = {c: {"n": 0, "pass": 0, "no_code": 0, "compile_error": 0,
                 "functional_fail": 0, "timeout": 0, "sim_error": 0,
                 "truncated": 0} for c in conditions}
    done: set[tuple[str, str]] = set()

    if resume and pred_path.exists():
        with open(pred_path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue  # a truncated final line from a killed session
                key = (r["problem_id"], r["condition"])
                if key in done:
                    continue
                done.add(key)
                s = stats.setdefault(
                    r["condition"],
                    {"n": 0, "pass": 0, "no_code": 0, "compile_error": 0,
                     "functional_fail": 0, "timeout": 0, "sim_error": 0,
                     "truncated": 0},
                )
                s["n"] += 1
                s[r["status"]] = s.get(r["status"], 0) + 1
                s["truncated"] += int(r.get("truncated", False))
        if done:
            print(f"[eval] resuming: {len(done)} predictions already present")
        # A killed session can leave a half-written final line. Appending to it
        # would corrupt the next record, so truncate back to the last newline.
        blob = pred_path.read_bytes()
        if blob and not blob.endswith(b"\n"):
            cut = blob.rfind(b"\n")
            pred_path.write_bytes(blob[: cut + 1] if cut >= 0 else b"")

    mode = "a" if (resume and pred_path.exists()) else "w"
    written = 0
    with open(pred_path, mode, encoding="utf-8") as f:
        for p in problems:
            seed = int(hashlib.sha1(p["id"].encode()).hexdigest()[:8], 16)
            ctxs = build_contexts(p, index, k, token_len, seed)
            for cond in conditions:
                if (p["id"], cond) in done:
                    continue
                msgs = build_prompt(p["prompt"], ctxs[cond], system=system)
                t0 = time.time()
                try:
                    completion = gen(msgs)
                    err = None
                except Exception as e:  # keep the run alive
                    completion, err = "", f"{type(e).__name__}: {e}"
                latency = time.time() - t0
                truncated = bool(getattr(gen, "last_truncated", False))
                diag = completion_stats(completion)

                code = extract_code(completion) if completion else None
                if code is None:
                    status = "no_code"
                else:
                    res = run_verilogeval(
                        {"test.sv": p["test"], "ref.sv": p["ref"], "cand.sv": code},
                        timeout=timeout,
                    )
                    status = res.status

                reasoning_tokens = counter(diag["reasoning"]) if completion else 0
                answer_tokens = counter(diag["answer"]) if completion else 0
                completion_tokens = reasoning_tokens + answer_tokens

                s = stats[cond]
                s["n"] += 1
                s[status] = s.get(status, 0) + 1
                s["truncated"] += int(truncated)

                f.write(json.dumps({
                    "problem_id": p["id"],
                    "condition": cond,
                    "model": model_name,
                    "prompt_sha": prompt_hash(msgs),
                    "prompt_format": prompt_format,
                    "context_chars": len(ctxs[cond] or ""),
                    "completion": completion,
                    "code": code,
                    "status": status,
                    "truncated": truncated,
                    "has_answer": diag["has_answer"],
                    "reasoning_tokens": reasoning_tokens,
                    "answer_tokens": answer_tokens,
                    "completion_tokens": completion_tokens,
                    "error": err,
                    "latency_s": round(latency, 3),
                }, ensure_ascii=False) + "\n")
                f.flush()
                written += 1
                print(f"{p['id']:>8} {cond:<7} {status:<16} {latency:5.1f}s"
                      f"{' TRUNC' if truncated else ''}", flush=True)
                if (on_progress is not None and progress_every > 0
                        and written % progress_every == 0):
                    try:
                        on_progress(len(done) + written, stats)
                    except Exception as e:  # a snapshot must not kill the run
                        print(f"[eval] WARNING: progress callback failed: "
                              f"{type(e).__name__}: {e}", flush=True)

    metrics = {
        "model": model_name,
        "prompt_format": prompt_format,
        "max_tokens": max_tokens,
        "n_problems": len(problems),
        "kb": kb_info(),
        "k": k,
        "conditions": {
            c: {
                **v,
                "pass@1": (v["pass"] / v["n"] if v["n"] else 0.0),
                "no_code_rate": (v["no_code"] / v["n"] if v["n"] else 0.0),
                "truncated_rate": (v["truncated"] / v["n"] if v["n"] else 0.0),
            }
            for c, v in stats.items()
        },
    }
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics["conditions"], indent=2))
    print(f"[eval] -> {run_dir}")
    return metrics


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["lmstudio", "hf"], default="lmstudio")
    ap.add_argument("--model", default="qwen2.5-coder-1.5b-instruct-mlx")
    ap.add_argument("--base-url", default="http://localhost:1234/v1")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--conditions", default="none,rag,random")
    ap.add_argument("--limit", type=int, default=5)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--prompt-format", choices=["code", "cot"], default="code")
    ap.add_argument("--out", default=None)
    ap.add_argument("--fresh", action="store_true", help="ignore an existing predictions.jsonl")
    a = ap.parse_args(argv)

    if a.backend == "lmstudio":
        gen = LMStudioGen(a.model, a.base_url, a.max_tokens)
    else:
        gen = HFGen(a.model, a.adapter, a.max_tokens)
    evaluate(
        gen,
        conditions=tuple(a.conditions.split(",")),
        limit=a.limit,
        k=a.k,
        prompt_format=a.prompt_format,
        out_dir=Path(a.out) if a.out else None,
        model_name=a.model,
        resume=not a.fresh,
        max_tokens=a.max_tokens,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
