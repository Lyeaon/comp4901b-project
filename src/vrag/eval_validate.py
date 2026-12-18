"""Validate the VerilogEval harness itself.

The proposal promises "validate the evaluator with correct and deliberately
incorrect RTL". This does exactly that:
  * every `_ref.sv` renamed to TopModule must PASS
  * at least one mutation of each reference must be rejected

Three outcomes per problem:
  pass     reference passes
  invalid  the reference itself does not compile/pass -> the task is unwinnable
           with the shipped testbench and must be excluded from the denominator
           (e.g. Prob099 references ports Y2/Y4 that the reference lacks)
  fail     anything else (timeout, simulator error) -> harness problem
"""
from __future__ import annotations

import argparse
import re
from concurrent.futures import ThreadPoolExecutor

from .paths import SPEC2RTL
from .sandbox import run_verilogeval
from .tbgen import mutants


def _as_topmodule(ref: str) -> str:
    return re.sub(r"\bRefModule\b", "TopModule", ref)


def check_one(item: dict, test_mutant: bool = True, timeout: float = 90.0) -> dict:
    base = {"test.sv": item["test"], "ref.sv": item["ref"], "cand.sv": item["top"]}
    good = run_verilogeval(base, timeout=timeout).status
    out = {"id": item["id"], "ref": good, "mutant": "-"}

    if test_mutant and good == "pass":
        detected = "not_detected"
        for m in mutants(item["ref"], 6):
            r = run_verilogeval({**base, "cand.sv": _as_topmodule(m)}, timeout=timeout).status
            if r == "functional_fail":
                detected = "detected"
                break
        out["mutant"] = detected
    return out


def load(limit: int | None = None) -> list[dict]:
    out = []
    for p in sorted(SPEC2RTL.glob("*_prompt.txt")):
        stem = p.name[: -len("_prompt.txt")]
        test, ref = SPEC2RTL / f"{stem}_test.sv", SPEC2RTL / f"{stem}_ref.sv"
        if not (test.exists() and ref.exists()):
            continue
        ref_txt = ref.read_text(encoding="utf-8")
        out.append(
            {
                "id": stem.split("_")[0],
                "test": test.read_text(encoding="utf-8"),
                "ref": ref_txt,
                "top": _as_topmodule(ref_txt),
            }
        )
        if limit and len(out) >= limit:
            break
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--no-mutant", action="store_true")
    ap.add_argument("--timeout", type=float, default=90.0)
    a = ap.parse_args(argv)

    items = load(a.limit)
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        res = list(ex.map(lambda it: check_one(it, not a.no_mutant, a.timeout), items))

    passed = [r for r in res if r["ref"] == "pass"]
    invalid = [r for r in res if r["ref"] in ("compile_error", "functional_fail")]
    broken = [r for r in res if r["ref"] not in ("pass", "compile_error", "functional_fail")]
    detected = [r for r in passed if r["mutant"] == "detected"]

    print(f"[validate] refs pass:    {len(passed)}/{len(items)}")
    print(f"[validate] invalid tasks: {len(invalid)}  {[r['id'] for r in invalid]}")
    print(f"[validate] harness errors:{len(broken)}  {[(r['id'], r['ref']) for r in broken]}")
    if not a.no_mutant:
        print(f"[validate] mutants detected: {len(detected)}/{len(passed)} of passing refs")
        nd = [r["id"] for r in passed if r["mutant"] != "detected"]
        if nd:
            print(f"[validate] mutants not detected (weak/neutral mutation): {nd}")

    ok = not broken and not invalid
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
