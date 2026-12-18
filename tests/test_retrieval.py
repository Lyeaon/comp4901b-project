"""Retrieval corpus tests (pure Python, no iverilog)."""
from vrag.retrieval import BM25Index, chunk_files, clean_query, random_context


def test_corpus_has_target_size():
    chunks = chunk_files()
    assert len(chunks) >= 100, f"proposal requires 100-300 chunks, got {len(chunks)}"
    assert all(c["text"].strip() for c in chunks)
    assert all("id" in c and "source" in c for c in chunks)


def test_section_chunking_produces_unique_ids():
    chunks = chunk_files()
    ids = [c["id"] for c in chunks]
    assert len(ids) == len(set(ids))
    assert any("#" in i for i in ids), "expected section-level chunk ids"


def test_clean_query_removes_benchmark_boilerplate():
    prompt = (
        "I would like you to implement a module named TopModule with the following\n"
        "interface. All input and output ports are one bit unless otherwise\n"
        "specified.\n\n - output zero\n\n"
        "The module should always output a LOW."
    )
    q = clean_query(prompt)
    assert "I would like you to implement" not in q
    assert "one bit unless otherwise" not in q
    assert "output zero" in q and "LOW" in q


def test_bm25_returns_ranked_hits():
    chunks = chunk_files()
    idx = BM25Index(chunks)
    hits = idx.search("shift register with clock enable", k=3)
    assert len(hits) == 3
    assert hits[0]["score"] >= hits[1]["score"] >= hits[2]["score"]


def test_random_context_is_deterministic_and_excludes_retrieved():
    chunks = chunk_files()
    ids = {chunks[0]["id"]}
    a = random_context(chunks, ids, 200, lambda s: len(s) // 4, seed=7, k=3)
    b = random_context(chunks, ids, 200, lambda s: len(s) // 4, seed=7, k=3)
    assert a == b
    assert chunks[0]["text"] not in a
