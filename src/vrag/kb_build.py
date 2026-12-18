"""Audit the BM25 knowledge base.

The RAG condition is only meaningful if retrieval is actually discriminating.
With a small generic corpus BM25 returns almost everything for every query,
which turns the "retrieval" arm into "more prompt". This command reports the
corpus size, the token budget, how retrieval behaves on the real evaluation
prompts, and — when labels exist — precision@k / recall@k / MRR.

It also reports two failure modes that matter for the write-up:

* **harm** — the spec does not mention a clock or reset, but a retrieved
  *code template* declares one as a port. That is how a retrieved ANSI-port
  snippet with `clk`/`rst_n` makes the model hallucinate signals the interface
  never had.
* **contamination** — 8-gram overlap between a KB chunk and a VerilogEval
  reference or prompt.

    python -m vrag.kb_build
    python -m vrag.kb_build --k 3 --show 5
    python -m vrag.kb_build --write-labels 30   # labelling template

Writes data/kb_index.json (stats only; the index is rebuilt at eval time).
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict

from .kb_build_v2 import jaccard, shingles
from .paths import DATA, SPEC2RTL
from .retrieval import BM25Index, chunk_files, clean_query, kb_info

LABELS = DATA / "kb_labels.json"
LABELS_MD = DATA / "kb_labels.md"

CLOCK_RE = re.compile(r"\b(clk|clock|posedge|negedge)\b", re.I)
RESET_RE = re.compile(r"\b(rst|rst_n|reset|resetn|reset_n|areset|aresetn|sreset|nreset)\b", re.I)
CLK_PORT = re.compile(r"\b(input|output|inout)\b[^;,\n]*\b(clk|clock)\b", re.I)
RST_PORT = re.compile(
    r"\b(input|output|inout)\b[^;,\n]*\b(rst|rst_n|reset|resetn|reset_n|areset|aresetn|sreset|nreset)\b",
    re.I,
)
FENCE = re.compile(r"```[a-zA-Z]*\s*\n(.*?)```", re.S)
SEQ_RE = re.compile(r"\b(clk|clock|posedge|negedge|reset|rst|register|counter|shift)\b", re.I)
FSM_RE = re.compile(r"\b(fsm|state|transition|one-hot|sequence detect)\b", re.I)
MEM_RE = re.compile(r"\b(ram|rom|memory|fifo|register file|cache)\b", re.I)
ARITH_RE = re.compile(r"\b(add|adder|sub|multipl|div|alu|accumul|counter|increment)\b", re.I)


def _tokens(text: str) -> int:
    return max(1, len(text) // 4)


def _category(text: str) -> str:
    if MEM_RE.search(text):
        return "memory"
    if FSM_RE.search(text):
        return "fsm"
    if ARITH_RE.search(text):
        return "arithmetic"
    if SEQ_RE.search(text):
        return "sequential"
    return "combinational"


def _queries() -> list[tuple[str, str]]:
    prompts = sorted(SPEC2RTL.glob("*_prompt.txt"))
    return [(p.name.split("_")[0], p.read_text(encoding="utf-8", errors="ignore")) for p in prompts]


def _load_labels() -> dict[str, list[str]]:
    if not LABELS.exists():
        return {}
    try:
        raw = json.loads(LABELS.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return {k: list(v) for k, v in raw.items() if isinstance(v, list) and v}


def retrieval_metrics(hits: list[dict], labels: list[str], k: int) -> dict:
    """Precision@k, recall@k and reciprocal rank for one query."""
    ids = [h["id"] for h in hits]
    want = set(labels)
    found = [i for i, cid in enumerate(ids, 1) if cid in want]
    return {
        "precision": len(found) / k if k else 0.0,
        "recall": len(set(ids) & want) / len(want) if want else 0.0,
        "rr": 1.0 / found[0] if found else 0.0,
    }


def _harm(prompt: str, hits: list[dict]) -> dict:
    """Did retrieval hand the model a clock/reset port the spec never asked for?

    Mentions in prose are harmless. The failure mode is a *code template* whose
    port list includes `clk`/`rst`, which the model then copies into an
    interface that has neither.
    """
    parts = []
    for h in hits:
        blocks = [m.group(1) for m in FENCE.finditer(h["text"])]
        parts.extend(blocks if blocks else [h["text"]])
    code = "\n".join(parts)
    spec_clk, ctx_clk = bool(CLOCK_RE.search(prompt)), bool(CLK_PORT.search(code))
    spec_rst, ctx_rst = bool(RESET_RE.search(prompt)), bool(RST_PORT.search(code))
    return {
        "clock_injected": ctx_clk and not spec_clk,
        "reset_injected": ctx_rst and not spec_rst,
    }


def contamination(chunks: list[dict], threshold: float = 0.5) -> dict:
    """Max 8-gram Jaccard between each chunk and the evaluation corpus."""
    refs, prompts = [], []
    if SPEC2RTL.exists():
        refs = [shingles(p.read_text(encoding="utf-8", errors="ignore")) for p in sorted(SPEC2RTL.glob("*_ref.sv"))]
        prompts = [shingles(p.read_text(encoding="utf-8", errors="ignore")) for p in sorted(SPEC2RTL.glob("*_prompt.txt"))]
    worst = []
    flagged = []
    for c in chunks:
        g = shingles(c["text"])
        against = refs if c.get("kind") == "code" else prompts
        score = max((jaccard(g, r) for r in against), default=0.0)
        worst.append((score, c["id"]))
        if score >= threshold:
            flagged.append({"id": c["id"], "score": round(score, 3)})
    worst.sort(reverse=True)
    return {
        "threshold": threshold,
        "n_refs": len(refs),
        "n_prompts": len(prompts),
        "flagged": flagged,
        "max_score": round(worst[0][0], 3) if worst else 0.0,
        "max_id": worst[0][1] if worst else None,
        "top10": [{"id": cid, "score": round(s, 3)} for s, cid in worst[:10]],
    }


def write_labels_template(n: int = 30, k: int = 3, force: bool = False) -> dict[str, list[str]]:
    """Pick a stratified subset and write an empty labelling sheet + reading copy."""
    if LABELS.exists() and not force:
        try:
            existing = json.loads(LABELS.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            existing = {}
        if any(isinstance(v, list) and v for v in existing.values()):
            raise SystemExit(f"[kb] {LABELS} already has labels; pass --force to overwrite")
    chunks = chunk_files()
    index = BM25Index(chunks)
    rows = [(pid, text) for pid, text in _queries()]
    by_cat: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for pid, text in rows:
        by_cat[_category(clean_query(text))].append((pid, text))

    picked: list[tuple[str, str]] = []
    cats = sorted(by_cat)
    per = max(1, n // max(1, len(cats)))
    for cat in cats:
        picked.extend(by_cat[cat][:per])
    # fill up deterministically if the categories are unbalanced
    for pid, text in rows:
        if len(picked) >= n:
            break
        if all(pid != p for p, _ in picked):
            picked.append((pid, text))
    picked = picked[:n]

    template = {pid: [] for pid, _ in picked}
    LABELS.write_text(json.dumps(template, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# Retrieval labelling sheet",
        "",
        "For each task, list the chunk ids that *should* be retrieved. Read the",
        "spec first, choose the chunks, then compare with the BM25 top-3 (shown",
        "last so it does not anchor you). Valid ids are in `data/kb/chunks.jsonl`.",
        "",
        f"Tasks: {len(picked)} · k = {k}",
        "",
    ]
    for pid, text in picked:
        hits = index.search(clean_query(text), k=k)
        lines += [f"## {pid} · {_category(clean_query(text))}", "", "```", text.strip(), "```", ""]
        lines.append("Labels: <!-- e.g. module03-wire-vs-reg#nets_versus_variables -->")
        lines.append("")
        lines.append("BM25 top-3: " + ", ".join(f"`{h['id']}`" for h in hits))
        lines.append("")
    LABELS_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"[kb] wrote {LABELS} ({len(picked)} tasks) and {LABELS_MD}")
    return template


def audit(k: int = 3, show: int = 3, kb_dir=None) -> dict:
    chunks = chunk_files(kb_dir) if kb_dir else chunk_files()
    if not chunks:
        raise SystemExit("[kb] no chunks found under data/kb/")
    index = BM25Index(chunks)

    queries = _queries()
    labels = _load_labels()

    top1, scores, hit_counts, examples = [], [], Counter(), []
    harm_clock, harm_reset = [], []
    prec, rec, rr = [], [], []
    by_cat: dict[str, list[int]] = defaultdict(lambda: [0, 0])

    for pid, text in queries:
        q = clean_query(text)
        hits = index.search(q, k=k)
        if not hits:
            continue
        top1.append(hits[0]["id"])
        scores.append(hits[0]["score"])
        for h in hits:
            hit_counts[h["id"]] += 1

        hm = _harm(text, hits)
        if hm["clock_injected"]:
            harm_clock.append(pid)
        if hm["reset_injected"]:
            harm_reset.append(pid)

        if pid in labels:
            m = retrieval_metrics(hits, labels[pid], k)
            prec.append(m["precision"])
            rec.append(m["recall"])
            rr.append(m["rr"])
            cat = _category(q)
            by_cat[cat][0] += m["recall"]
            by_cat[cat][1] += 1

        if len(examples) < show:
            examples.append(
                {
                    "problem": pid,
                    "category": _category(q),
                    "hits": [{"id": h["id"], "score": round(h["score"], 3)} for h in hits],
                }
            )

    n = len(scores) or 1
    info = kb_info(kb_dir) if kb_dir else kb_info()
    stats = {
        "kb": info,
        "chunks": len(chunks),
        "sources": len({c["source"] for c in chunks}),
        "modules": len({c.get("module", "") for c in chunks}),
        "kinds": dict(Counter(c.get("kind", "unknown") for c in chunks)),
        "chars_total": sum(len(c["text"]) for c in chunks),
        "tokens_est_total": sum(_tokens(c["text"]) for c in chunks),
        "tokens_est_p50": sorted(_tokens(c["text"]) for c in chunks)[len(chunks) // 2],
        "k": k,
        "queries": len(queries),
        "distinct_top1": len(set(top1)),
        "top1_score_mean": sum(scores) / n,
        "top1_score_min": min(scores) if scores else 0.0,
        "top1_score_max": max(scores) if scores else 0.0,
        "queries_with_zero_top1": sum(1 for s in scores if s <= 0),
        "chunks_never_retrieved": [c["id"] for c in chunks if hit_counts[c["id"]] == 0],
        "examples": examples,
        "harm": {
            "clock_injected": harm_clock,
            "reset_injected": harm_reset,
            "n_clock": len(harm_clock),
            "n_reset": len(harm_reset),
        },
        "contamination": contamination(chunks),
    }
    if prec:
        stats["labels"] = {
            "n": len(prec),
            "precision_at_k": sum(prec) / len(prec),
            "recall_at_k": sum(rec) / len(rec),
            "mrr": sum(rr) / len(rr),
            "by_category": {c: round(s / n_, 3) for c, (s, n_) in by_cat.items() if n_},
        }
    else:
        stats["labels"] = {"n": 0, "hint": f"run --write-labels 30 then fill {LABELS.name}"}

    print(f"[kb] chunks={stats['chunks']} modules={stats['modules']} files={stats['sources']} kinds={stats['kinds']}")
    print(
        f"[kb] format={stats['kb'].get('format')} "
        f"commit={str(stats['kb'].get('commit'))[:12]} "
        f"hash={str(stats['kb'].get('kb_hash'))[:16]}"
    )
    print(f"[kb] ~tokens total={stats['tokens_est_total']} p50/chunk={stats['tokens_est_p50']}")
    print(f"[kb] queries={stats['queries']} k={k}")
    print(
        f"[kb] top1 score mean={stats['top1_score_mean']:.2f} "
        f"min={stats['top1_score_min']:.2f} max={stats['top1_score_max']:.2f}"
    )
    print(f"[kb] distinct top1 chunks={stats['distinct_top1']}/{stats['chunks']}")
    print(f"[kb] queries with zero-scoring top1: {stats['queries_with_zero_top1']}")
    print(f"[kb] never retrieved: {len(stats['chunks_never_retrieved'])}")
    print(f"[kb] harm: clock injected on {len(harm_clock)} tasks, reset on {len(harm_reset)}")
    print(
        f"[kb] contamination: max 8-gram Jaccard={stats['contamination']['max_score']} "
        f"({stats['contamination']['max_id']}), flagged={len(stats['contamination']['flagged'])}"
    )
    if prec:
        lab = stats["labels"]
        print(
            f"[kb] labels n={lab['n']} P@{k}={lab['precision_at_k']:.2f} "
            f"R@{k}={lab['recall_at_k']:.2f} MRR={lab['mrr']:.2f}"
        )
    else:
        print(f"[kb] no labels yet: {stats['labels']['hint']}")
    for ex in examples:
        print(f"  {ex['problem']} [{ex['category']}]: " + ", ".join(f"{h['id']}({h['score']})" for h in ex["hits"]))

    if stats["distinct_top1"] < 0.2 * stats["chunks"]:
        print("[kb] WARNING: top1 is concentrated on few chunks; retrieval may be non-discriminating")
    return stats


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--show", type=int, default=3)
    ap.add_argument("--out", default=str(DATA / "kb_index.json"))
    ap.add_argument("--kb-dir", default=None, help="audit an alternative chunk directory")
    ap.add_argument("--write-labels", type=int, default=0, metavar="N")
    ap.add_argument("--force", action="store_true", help="overwrite an existing labelling sheet")
    a = ap.parse_args(argv)
    if a.write_labels:
        write_labels_template(a.write_labels, a.k, force=a.force)
        return 0
    stats = audit(a.k, a.show, a.kb_dir)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print(f"[kb] -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
