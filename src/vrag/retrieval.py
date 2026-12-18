"""BM25 retrieval over the frozen, attributable Verilog corpus.

Corpus: `data/kb/chunks.jsonl`, built by `vrag.kb_build_v2` from the CC BY 4.0
`learn_verilog` course. Each chunk carries `source_path`, `source_url`,
`license` and `commit`, so a retrieved passage can be traced back to an exact
upstream file. There is no fallback corpus: if the JSONL is missing, retrieval
returns nothing and `vrag preflight` fails loudly.

The random-context control draws from the same corpus, excluding the retrieved
chunks, and matches the token budget.
"""
from __future__ import annotations

import json
import random
import re
from pathlib import Path

from .paths import DATA, KB_CHUNKS, KB_MANIFEST

KB_DIR = DATA / "kb"

# VerilogEval prompts share a fixed preamble ("implement a module named
# TopModule with the following interface ... one bit unless otherwise
# specified"). Those words appear in every query, so BM25 ranks generic
# interface documentation above the task description. Strip the boilerplate
# before scoring; the task-specific text is what should drive retrieval.
_BOILERPLATE = [
    re.compile(
        r"I would like you to implement a module named \w+ with the following\s+interface\.",
        re.I,
    ),
    re.compile(r"All input and output ports are one bit unless otherwise\s+specified\.", re.I),
]

# Words that appear in nearly every Verilog document and every spec. BM25
# already down-weights common terms, but a short corpus of tutorial prose is
# dominated by them, so drop them before scoring. Domain nouns (mux, counter,
# latch, shift, fsm, ...) are deliberately kept.
STOPWORDS = frozenset(
    """a an the and or not of to in on for with is are be as by this that it its
    module modules input output inout wire reg logic always begin end assign
    endmodule bit bits signal signals value values port ports design circuit
    following one two three verilog systemverilog code rtl implement implemented
    use used can will must should when then else case if each other same
    different new also such only any all may more most some very just like
    you your we our they their has have had do does did""".split()
)


def tokenize(text: str) -> list[str]:
    """Identifier-ish tokens with benchmark/boilerplate stopwords removed."""
    return [w for w in re.findall(r"[A-Za-z_]\w*|\d+", text.lower()) if w not in STOPWORDS and len(w) > 1]


def clean_query(text: str) -> str:
    """Remove benchmark boilerplate so retrieval keys on the task, not the template."""
    for pat in _BOILERPLATE:
        text = pat.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


def _load_jsonl(path: Path) -> list[dict]:
    chunks: list[dict] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            c = json.loads(line)
            c.setdefault("source", c.get("source_path", ""))
            c.setdefault("title", c.get("id", ""))
            chunks.append(c)
    return chunks


def chunk_files(kb_dir: Path | None = None, chunks_path: Path | None = None) -> list[dict]:
    """Load the built JSONL corpus; return `[]` when it has not been built."""
    kb_dir = Path(kb_dir or KB_DIR)
    path = Path(chunks_path or (KB_CHUNKS if kb_dir == KB_DIR else kb_dir / "chunks.jsonl"))
    return _load_jsonl(path) if path.exists() else []


def kb_info(kb_dir: Path | None = None) -> dict:
    """Describe the corpus in use, for env.txt and metrics.json."""
    kb_dir = Path(kb_dir or KB_DIR)
    path = KB_CHUNKS if kb_dir == KB_DIR else kb_dir / "chunks.jsonl"
    manifest_path = KB_MANIFEST if kb_dir == KB_DIR else kb_dir / "manifest.json"
    info: dict = {
        "dir": str(kb_dir),
        "format": "jsonl" if path.exists() else "missing",
        "chunks_file": str(path) if path.exists() else None,
        "manifest": str(manifest_path) if manifest_path.exists() else None,
    }
    if manifest_path.exists():
        try:
            m = json.loads(manifest_path.read_text(encoding="utf-8"))
            info.update(
                {
                    "kb_hash": m.get("kb_hash"),
                    "commit": m.get("commit"),
                    "license": m.get("license"),
                    "repo": m.get("repo"),
                    "chunks": m.get("chunks"),
                    "tokens_est_total": m.get("tokens_est_total"),
                }
            )
        except (OSError, json.JSONDecodeError):
            info["manifest_error"] = True
    return info


class BM25Index:
    def __init__(self, chunks: list[dict], tokenizer=None):
        from rank_bm25 import BM25Okapi

        self.chunks = chunks
        self.tok = tokenizer or tokenize
        self.corpus = [self.tok(c["text"]) for c in chunks]
        self.bm25 = BM25Okapi(self.corpus) if self.corpus else None

    def search(self, query: str, k: int = 3) -> list[dict]:
        if not self.bm25:
            return []
        scores = self.bm25.get_scores(self.tok(query))
        order = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
        return [{**self.chunks[i], "score": float(scores[i])} for i in order]


def random_context(
    chunks: list[dict],
    exclude_ids: set[str],
    target_tokens: int,
    token_len,
    seed: int,
    k: int = 3,
) -> str:
    """Length-matched random context: same corpus, different chunks.

    Draws k chunks whose total token count is as close as possible to the
    retrieved context, without reusing retrieved ids. Deterministic per task.
    """
    rng = random.Random(seed)
    pool = [c for c in chunks if c["id"] not in exclude_ids]
    rng.shuffle(pool)
    picked, total = [], 0
    for c in pool:
        if len(picked) >= k and total >= target_tokens * 0.8:
            break
        picked.append(c)
        total += token_len(c["text"])
        if total >= target_tokens:
            break
    return "\n\n".join(c["text"] for c in picked)


def join(chunks: list[dict]) -> str:
    return "\n\n".join(c["text"] for c in chunks)
