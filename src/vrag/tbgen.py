"""Differential testbench generation.

CodeV-R1 RL prompts ship a golden module plus port metadata, but *no* testbench.
The reward therefore comes from differential testing: instantiate the golden and
the candidate side by side, drive identical stimulus, compare outputs.

Metadata per task (see data/grpo_prep.py):
    inputs  : [{"name","width"}]
    outputs : [{"name","width"}]
    clocks  : [{"name","polarity"}]        polarity 1 = posedge-triggered
    resets  : [{"name","polarity","sync"}] polarity 1 = active high
"""
from __future__ import annotations

import re

MODULE_RE = re.compile(r"\bmodule\s+([A-Za-z_]\w*)")


def namespace(code: str, prefix: str) -> tuple[str, list[str]]:
    """Prefix every declared module name.

    Both golden and candidate may declare helper modules with the same name;
    namespacing keeps them in separate scopes for a single iverilog compile.
    """
    names = MODULE_RE.findall(code)
    if not names:
        return code, []
    for n in names:
        code = re.sub(rf"\b{re.escape(n)}\b", prefix + n, code)
    return code, [prefix + n for n in names]


def _decl(port: dict, kind: str) -> str:
    w = int(port["width"])
    return f"{kind} {port['name']};" if w <= 1 else f"{kind} [{w - 1}:0] {port['name']};"


def build_tb(
    meta: dict,
    gold_top: str,
    dut_top: str,
    n_vec: int | None = None,
) -> str:
    ins = meta["inputs"]
    outs = meta["outputs"]
    clocks = meta.get("clocks") or []
    resets = meta.get("resets") or []
    clk_names = {c["name"] for c in clocks}
    rst_names = {r["name"] for r in resets}

    seq = bool(clocks)
    n = n_vec or (40 if seq else 24)

    lines: list[str] = []
    lines.append("`timescale 1ns/1ps")
    lines.append("module tb;")
    lines.append("  integer i, errors, skipped, compared, known;")
    lines.append("  reg known_v;")

    for p in ins:
        if p["name"] in clk_names or p["name"] in rst_names:
            continue
        lines.append("  " + _decl(p, "reg"))
    for p in outs:
        w = int(p["width"])
        rng = "" if w <= 1 else f"[{w - 1}:0] "
        lines.append(f"  wire {rng}{p['name']}_g, {p['name']}_d;")

    for c in clocks:
        lines.append(f"  reg {c['name']} = 0;")
        lines.append(f"  always #5 {c['name']} = ~{c['name']};")
    for r in resets:
        lines.append(f"  reg {r['name']} = 0;")

    conn_g, conn_d = [], []
    for p in ins:
        conn_g.append(f".{p['name']}({p['name']})")
        conn_d.append(f".{p['name']}({p['name']})")
    for p in outs:
        conn_g.append(f".{p['name']}({p['name']}_g)")
        conn_d.append(f".{p['name']}({p['name']}_d)")

    lines.append(f"  {gold_top} u_gold({', '.join(conn_g)});")
    lines.append(f"  {dut_top} u_dut({', '.join(conn_d)});")

    # comparison block (shared by both modes)
    cmp_lines = ["    known = 1;"]
    for p in outs:
        cmp_lines.append(f"    if ($isunknown({p['name']}_g)) known = 0;")
    cmp_lines.append("    if (known) begin")
    cmp_lines.append("      compared = compared + 1;")
    for p in outs:
        n_ = p["name"]
        cmp_lines.append(
            f"      if ({n_}_d !== {n_}_g) begin errors = errors + 1; "
            f'$display("MISMATCH {n_} i=%0d dut=%b gold=%b", i, {n_}_d, {n_}_g); end'
        )
    cmp_lines.append("    end else skipped = skipped + 1;")

    rand = " ".join(
        f"{p['name']} = $random;"
        for p in ins
        if p["name"] not in clk_names and p["name"] not in rst_names
    )

    body: list[str] = ["  initial begin", "    errors = 0; skipped = 0; compared = 0;"]

    if not seq:
        body.append(f"    for (i = 0; i < {n}; i = i + 1) begin")
        if rand:
            body.append(f"      {rand}")
        body.append("      #1;")
        body += cmp_lines
        body.append("    end")
    else:
        sample = "posedge" if int(clocks[0]["polarity"]) else "negedge"
        drive = "negedge" if sample == "posedge" else "posedge"
        clk = clocks[0]["name"]

        # reset sequence (sync/async both work with a synchronous release)
        for r in resets:
            active = int(r["polarity"])
            body.append(
                f"    {r['name']} = {active}; repeat (3) @({sample} {clk}); "
                f"{r['name']} = {1 - active}; @({sample} {clk});"
            )
        if not resets:
            body.append(f"    repeat (3) @({sample} {clk});")

        body.append(f"    for (i = 0; i < {n}; i = i + 1) begin")
        body.append(f"      @({drive} {clk});")
        if rand:
            body.append(f"      {rand}")
        body.append(f"      @({sample} {clk}); #1;")
        body += ["  " + l for l in cmp_lines]
        body.append("    end")

    body += [
        "    if (errors == 0 && compared * 2 >= "
        + str(n)
        + ') $display("PASS");',
        '    else if (errors == 0 && compared == 0) $display("FAIL all_x");',
        '    else if (errors == 0) $display("FAIL too_few compared=%0d", compared);',
        '    else $display("FAIL errors=%0d compared=%0d skipped=%0d", errors, compared, skipped);',
        "    $finish;",
        "  end",
    ]

    lines += body
    lines.append("endmodule")
    return "\n".join(lines) + "\n"


def mutate(code: str) -> str:
    """Crude mutation used to prove the testbench can actually fail.

    Flips one constant / operator. If the mutant still passes, the testbench is
    too weak (or the mutation was semantically neutral).
    """
    return mutants(code, 1)[0]


def mutants(code: str, n: int = 5) -> list[str]:
    """Return up to n distinct single-edit variants of `code`."""
    subs = [
        (r"\+", "-"),
        (r"(?<![<>=!])-(?![>])", "+"),
        (r"1'b0", "1'b1"),
        (r"1'b1", "1'b0"),
        (r"&&", "||"),
        (r"==", "!="),
        (r"<=", "="),
        (r"\^", "&"),
        (r"~", ""),
        (r"\[0\]", "[1]"),
    ]
    out, seen = [], {code}
    for pat, rep in subs:
        new = re.sub(pat, rep, code, count=1)
        if new != code and new not in seen:
            out.append(new)
            seen.add(new)
        if len(out) >= n:
            break
    return out or [code]
