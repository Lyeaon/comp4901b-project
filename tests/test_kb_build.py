"""KB build/audit tests. Pure Python: no network, no iverilog."""
from __future__ import annotations

import json

from vrag.kb_build import _harm, retrieval_metrics
from vrag.kb_build_v2 import (
    _module_of,
    build,
    clean_code,
    clean_markdown,
    dedupe,
    jaccard,
    shingles,
    split_sections,
)
from vrag.retrieval import chunk_files, kb_info

from pathlib import Path


def test_clean_markdown_drops_nav_media_and_meta():
    raw = "\n".join(
        [
            "# Module 03",
            "**Module id:** module03",
            "[← Previous](../m2/README.md) · [Course README](../README.md)",
            "![diagram](assets/x.png)",
            "[![badge](b.svg)](u)",
            "Real text stays.",
            "---",
        ]
    )
    out = clean_markdown(raw)
    assert "Real text stays." in out
    assert "assets/x.png" not in out
    assert "Module id" not in out
    assert "Course README" not in out
    assert "---" not in out


def test_split_sections_strips_slide_prefix_and_drops_lab_slides():
    text = (
        "# M\n\n## Slide 1 — Nets versus variables\n\n" + "A wire is driven by assign. " * 5 + "\n\n"
        "## Slide 3 — Browser lab\n\n" + "Open the lab and click things. " * 5 + "\n"
    )
    sections = split_sections(text)
    assert [t for t, _ in sections] == ["Nets versus variables"]


def test_split_sections_filters_lab_sentences_but_keeps_code():
    text = (
        "# M\n\n## Slide 4 — Real Verilog practice\n\n"
        "In the real Verilog track, open this module’s examples folder. "
        "A flip-flop updates on the clock edge. If Icarus is available, run a syntax-only compile.\n\n"
        "```verilog\nmodule ff(input clk, input d, output reg q);\nendmodule\n```\n"
    )
    (_, body), = split_sections(clean_markdown(text))
    assert "flip-flop updates" in body
    assert "examples folder" not in body
    assert "syntax-only" not in body
    assert "module ff" in body


def test_clean_code_drops_syntax_check_comments():
    code = "module a; endmodule\n// iverilog -t null a.v\n// real comment"
    out = clean_code(code)
    assert "iverilog" not in out
    assert "real comment" in out


def test_module_of_handles_nested_examples():
    p = Path("root/module14-counter-lab/examples/counter_demo/counter_demo.v")
    assert _module_of(p) == "module14-counter-lab"


def test_dedupe_exact_and_near_duplicates():
    text = "A counter increments on every clock edge and wraps at the terminal count. " * 4
    near = text.replace("every", "each")
    chunks = [
        {"id": "a", "text": text},
        {"id": "b", "text": text},
        {"id": "c", "text": near},
        {"id": "d", "text": "A shift register moves bits one position per clock. " * 4},
    ]
    kept, dropped = dedupe(chunks, threshold=0.2)
    assert dropped == 2
    assert {c["id"] for c in kept} == {"a", "d"}


def test_jaccard_and_shingles():
    a = shingles("the quick brown fox jumps over the lazy dog")
    b = shingles("the quick brown fox jumps over the lazy dog")
    assert jaccard(a, b) == 1.0
    assert jaccard(a, shingles("completely different words here entirely")) == 0.0


def test_retrieval_metrics():
    hits = [{"id": "x"}, {"id": "y"}, {"id": "z"}]
    m = retrieval_metrics(hits, ["y", "z"], k=3)
    assert m["precision"] == 2 / 3
    assert m["recall"] == 1.0
    assert m["rr"] == 0.5
    miss = retrieval_metrics(hits, ["nope"], k=3)
    assert miss == {"precision": 0.0, "recall": 0.0, "rr": 0.0}


def test_harm_only_flags_clock_ports_in_code_templates():
    hits = [
        {
            "id": "a",
            "text": "Prose about clocks is harmless.\n```verilog\nmodule m(input a, output y);\n```",
        }
    ]
    assert _harm("output y follows a", hits)["clock_injected"] is False

    hits = [{"id": "b", "text": "```verilog\nmodule m(input clk, output y);\n```"}]
    assert _harm("output y follows a", hits)["clock_injected"] is True
    assert _harm("on posedge clk, y follows a", hits)["clock_injected"] is False


def _fixture(tmp_path: Path) -> Path:
    src = tmp_path / "src"
    mod = src / "module03-wire-vs-reg"
    (mod / "examples" / "wire_reg").mkdir(parents=True)
    (src / "manifest.json").write_text(
        json.dumps(
            {
                "repo": "universal-verification-methodology/learn_verilog",
                "commit": "deadbeef",
                "license": "CC-BY-4.0",
                "source_url": "https://github.com/example/tree/deadbeef",
                "files": [],
            }
        )
    )
    (mod / "transcript.md").write_text(
        "# Module 03\n\n## Slide 1 — wire vs reg\n\n"
        + "A wire is driven by continuous assign and a reg inside an always block. " * 3
        + "\n\n## Slide 3 — Browser lab\n\nopen the lab\n"
    )
    (mod / "examples" / "wire_reg" / "wire_vs_reg.v").write_text(
        "module wire_reg_demo(input a, output y);\n  assign y = a;\nendmodule\n"
    )
    (src / "LICENSE").write_text("CC BY 4.0")
    return src


def test_build_emits_attributable_chunks(tmp_path):
    src = _fixture(tmp_path)
    out = tmp_path / "kb"
    manifest = build(src, out, decontam=False, quiet=True)

    rows = [json.loads(line) for line in (out / "chunks.jsonl").read_text().splitlines() if line]
    assert rows and len(rows) == manifest["chunks"]
    for c in rows:
        assert c["source_url"].startswith("https://github.com/universal-verification-methodology/learn_verilog/blob/deadbeef/")
        assert c["license"] == "CC-BY-4.0"
        assert c["commit"] == "deadbeef"
        assert c["module"] == "module03-wire-vs-reg"
    assert any(c["kind"] == "code" for c in rows)
    assert (out / "SOURCES.md").exists() and (out / "NOTICE").exists()
    assert (out / "LICENSE-learn_verilog").read_text() == "CC BY 4.0"
    assert manifest["kb_hash"] == __import__("hashlib").sha256((out / "chunks.jsonl").read_bytes()).hexdigest()

    # The built JSONL is what retrieval loads, and kb_info reports provenance.
    loaded = chunk_files(out)
    assert [c["id"] for c in loaded] == [c["id"] for c in rows]
    info = kb_info(out)
    assert info["format"] == "jsonl"
    assert info["commit"] == "deadbeef"
    assert info["license"] == "CC-BY-4.0"


def test_real_corpus_is_attributable():
    chunks = chunk_files()
    assert len(chunks) >= 100
    assert all(c.get("source_url") and c.get("license") and c.get("commit") for c in chunks)
    assert {c["license"] for c in chunks} == {"CC-BY-4.0"}
    assert len({c["id"] for c in chunks}) == len(chunks)


def test_missing_jsonl_has_no_fallback(tmp_path):
    # There is exactly one corpus format now: no markdown fallback.
    (tmp_path / "legacy.md").write_text("## Section\n\nThis must not be indexed.\n")
    assert chunk_files(tmp_path) == []
    assert kb_info(tmp_path)["format"] == "missing"
