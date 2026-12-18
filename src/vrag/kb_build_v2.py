"""Build the attributable Verilog knowledge base from `learn_verilog`.

The builder consumes the CC BY 4.0 `learn_verilog` course at a pinned commit
and emits chunks that carry `source_path`, `source_url`, `license` and
`commit`, so every retrieved passage is traceable to an exact upstream file.

Pipeline:
    fetch (vrag.kb_fetch) -> clean -> split -> dedupe -> decontaminate -> write

Outputs under `data/kb/`:
    chunks.jsonl    one JSON object per retrieval chunk
    manifest.json   commit, licence, per-file hashes, KB hash
    SOURCES.md      generated provenance table
    NOTICE          CC BY 4.0 attribution
    LICENSE-learn_verilog

    python -m vrag.kb_build_v2
    python -m vrag.kb_build_v2 --src data/kb_src/learn_verilog/<sha>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import time
from collections import Counter
from pathlib import Path

from .paths import KB_DIR, KB_SRC, SPEC2RTL

REPO = "universal-verification-methodology/learn_verilog"
LICENSE = "CC-BY-4.0"

# Modules 00 and 19 are intro/wrap-up: most slides are course logistics, but
# one or two carry real RTL framing. Keep only those sections.
KEEP_TITLES = {
    "module00-intro": {"welcome to verilog rtl", "why rtl matters"},
    "module19-wrap": {"verilog path complete", "what you can do now"},
}

DROP_TITLES = {
    "browser lab",
    "your turn",
    "media",
    "files",
    "outcomes",
    "two tracks (pick one or both)",
    "prompts",
    "stretch (optional)",
    "next",
    "checklist",
    "setup (track a)",
    "setup (track b)",
}

# Sentences that only tell the reader how to drive the browser lab or run a
# syntax check. They add tokens but no retrievable knowledge.
LAB_SENTENCE = re.compile(
    r"(in the browser lab track|in the real verilog track|"
    r"open (this module['’]s )?examples folder|open the .* from the tools page|"
    r"load the starter|work (a few|the) challenges|use check|"
    r"if icarus is available|run a syntax-only compile|"
    r"check off the track|open \[examples\.md\]|open \[checklist\.md\])",
    re.I,
)

FENCE = re.compile(r"```(?:verilog|systemverilog|sv)?\s*\n(.*?)```", re.S)
IMG = re.compile(r"^\s*!\[.*?\]\(.*?\)\s*$")
BADGE = re.compile(r"^\s*\[!\[")
NAV = re.compile(r"^\s*\[(←|→)|· \[Course README\]|^\s*\[.*?\]\(.*?\)\s*$")
META = re.compile(r"^\s*\*\*(Module id|Lab|Tracks|Kind):\*\*")
SLIDE = re.compile(r"^Slide\s+\d+\s*[—–-]\s*", re.I)


def tokens(text: str) -> int:
    return max(1, len(text) // 4)


def _clean_lines(text: str) -> str:
    out = []
    for line in text.replace("\r\n", "\n").replace("\r", "\n").splitlines():
        if IMG.match(line) or BADGE.match(line) or META.match(line):
            continue
        if NAV.match(line) and "](" in line:
            continue
        if line.strip() in {"---", "***"}:
            continue
        out.append(line.rstrip())
    return "\n".join(out)


def _filter_lab_sentences(text: str) -> str:
    """Drop lab-navigation sentences outside fenced code blocks."""
    out, in_code = [], False
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            in_code = not in_code
            out.append(line)
            continue
        if in_code or not line.strip():
            out.append(line)
            continue
        kept = [s for s in re.split(r"(?<=[.!?])\s+", line) if not LAB_SENTENCE.search(s)]
        if kept:
            out.append(" ".join(kept))
    return "\n".join(out)


def clean_markdown(text: str) -> str:
    text = _clean_lines(text)
    text = _filter_lab_sentences(text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_sections(text: str) -> list[tuple[str, str]]:
    """Split on `##` headings; strip the `Slide N — ` prefix from titles."""
    sections: list[tuple[str, list[str]]] = []
    current: tuple[str, list[str]] | None = None
    for line in text.splitlines():
        if line.startswith("## "):
            if current:
                sections.append(current)
            title = SLIDE.sub("", line[3:].strip()).strip()
            current = (title, [])
        elif current is not None:
            current[1].append(line)
    if current:
        sections.append(current)

    out = []
    for title, body in sections:
        if title.lower() in DROP_TITLES:
            continue
        body = "\n".join(body).strip()
        if len(body) < 40:
            continue
        out.append((title, body))
    return out


def split_long(text: str, max_tokens: int = 400) -> list[str]:
    if tokens(text) <= max_tokens:
        return [text]
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    parts, buf = [], ""
    for p in paras:
        candidate = f"{buf}\n\n{p}".strip()
        if buf and tokens(candidate) > max_tokens:
            parts.append(buf)
            buf = p
        else:
            buf = candidate
    if buf:
        parts.append(buf)
    return parts


def extract_code(body: str) -> tuple[str, list[str]]:
    blocks = [m.group(1).strip() for m in FENCE.finditer(body)]
    prose = FENCE.sub("", body)
    prose = re.sub(r"\n{3,}", "\n\n", prose).strip()
    return prose, [b for b in blocks if b]


def slug(title: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", title.strip().lower()).strip("_")
    return s[:60] or "section"


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())


def shingles(text: str, n: int = 8) -> set[tuple[str, ...]]:
    w = _words(text)
    return {tuple(w[i : i + n]) for i in range(max(0, len(w) - n + 1))}


def jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _module_of(path: Path) -> str:
    """The `moduleNN-...` directory, even for nested example files."""
    for part in path.parts:
        if re.match(r"^module\d{2}-", part):
            return part
    return path.parent.name


def clean_code(code: str) -> str:
    """Drop syntax-check chatter that is not Verilog knowledge."""
    keep = []
    for line in code.replace("\r\n", "\n").splitlines():
        if re.match(r"^\s*//.*\b(iverilog|vvp|syntax[- ]only)\b", line, re.I):
            continue
        keep.append(line.rstrip())
    return re.sub(r"\n{3,}", "\n\n", "\n".join(keep)).strip()


def _make_chunk(module: str, title: str, text: str, kind: str, path: Path, commit: str) -> dict:
    return {
        "id": f"{module}#{slug(title)}",
        "module": module,
        "title": title,
        "kind": kind,
        "text": text,
        "source": path.name,
        "source_path": path.as_posix(),
        "source_url": f"https://github.com/{REPO}/blob/{commit}/{path.as_posix()}",
        "license": LICENSE,
        "commit": commit,
    }


def collect(src_dir: Path, commit: str) -> list[dict]:
    chunks: list[dict] = []

    # Example files first: they are the authoritative, clean version of the
    # snippets that slide 4 re-prints, so dedupe keeps the .v source.
    for path in sorted(src_dir.glob("module*/examples/**/*.v")):
        module = _module_of(path)
        rel = path.relative_to(src_dir)
        code = clean_code(path.read_text(encoding="utf-8", errors="ignore"))
        if not code:
            continue
        names = re.findall(r"\bmodule\s+(\w+)", code)
        title = f"{', '.join(names[:2])} example" if names else path.stem
        chunks.append(_make_chunk(module, title, code, "code", rel, commit))

    for path in sorted(src_dir.glob("module*/transcript.md")):
        module = _module_of(path)
        rel = path.relative_to(src_dir)
        text = clean_markdown(path.read_text(encoding="utf-8", errors="ignore"))
        keep = KEEP_TITLES.get(module)
        for title, body in split_sections(text):
            if keep is not None and title.lower() not in keep:
                continue
            for part in split_long(body):
                prose, code = extract_code(part)
                if tokens(prose) >= 30:
                    chunks.append(_make_chunk(module, title, f"## {title}\n\n{prose}", "prose", rel, commit))
                for i, block in enumerate(code):
                    block = clean_code(block)
                    if not block:
                        continue
                    label = title if len(code) == 1 else f"{title} (code {i + 1})"
                    chunks.append(_make_chunk(module, label, block, "code", rel, commit))

    # The syllabus index gives the corpus a short "what exists" overview.
    for path in sorted(src_dir.glob("docs/MODULES.md")):
        rel = path.relative_to(src_dir)
        body = clean_markdown(path.read_text(encoding="utf-8", errors="ignore"))
        body = re.sub(r"\n{3,}", "\n\n", body).strip()
        if tokens(body) >= 30:
            chunks.append(_make_chunk("docs", "Course module index", f"## Course module index\n\n{body}", "prose", rel, commit))

    # stable ids: append a suffix only when the same module/title repeats
    seen: Counter[str] = Counter()
    for c in chunks:
        seen[c["id"]] += 1
        if seen[c["id"]] > 1:
            c["id"] = f"{c['id']}_{seen[c['id']]}"
    return chunks


def dedupe(chunks: list[dict], threshold: float = 0.8) -> tuple[list[dict], int]:
    kept: list[dict] = []
    exact: set[str] = set()
    grams: list[set] = []
    dropped = 0
    for c in chunks:
        norm = " ".join(_words(c["text"]))
        h = hashlib.sha256(norm.encode()).hexdigest()
        if h in exact:
            dropped += 1
            continue
        g = shingles(c["text"])
        if any(jaccard(g, prev) > threshold for prev in grams):
            dropped += 1
            continue
        exact.add(h)
        grams.append(g)
        kept.append(c)
    return kept, dropped


def load_eval_corpus(spec2rtl: Path | None = None) -> tuple[list[set], list[set]]:
    root = Path(spec2rtl or SPEC2RTL)
    refs, prompts = [], []
    if not root.exists():
        return refs, prompts
    for p in sorted(root.glob("*_ref.sv")):
        refs.append(shingles(p.read_text(encoding="utf-8", errors="ignore")))
    for p in sorted(root.glob("*_prompt.txt")):
        prompts.append(shingles(p.read_text(encoding="utf-8", errors="ignore")))
    return refs, prompts


def decontaminate(
    chunks: list[dict],
    refs: list[set],
    prompts: list[set],
    threshold: float = 0.7,
) -> tuple[list[dict], list[dict]]:
    kept, hits = [], []
    for c in chunks:
        g = shingles(c["text"])
        against = refs if c["kind"] == "code" else prompts
        score = max((jaccard(g, r) for r in against), default=0.0)
        if score > threshold:
            hits.append({"id": c["id"], "score": round(score, 3), "kind": c["kind"]})
        else:
            kept.append(c)
    return kept, hits


def _write_sources(out_dir: Path, chunks: list[dict], commit: str, dropped: dict) -> None:
    by_module: dict[str, list[dict]] = {}
    for c in chunks:
        by_module.setdefault(c["module"], []).append(c)
    lines = [
        "# Knowledge base sources",
        "",
        "This corpus is generated from **learn_verilog**, an open Verilog course",
        "published under **CC BY 4.0**. The text is upstream content, not",
        "written by this project.",
        "",
        f"- Upstream: <https://github.com/{REPO}>",
        f"- Commit: `{commit}`",
        f"- Licence: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)",
        f"- Built by: `vrag.kb_build_v2` (see `manifest.json` for file hashes)",
        "",
        "## What was changed",
        "",
        "- Only text files were downloaded (READMEs, transcripts, `.v` examples);",
        "  audio, video, slides and images were not used.",
        "- Markdown was split on `##` headings and the `Slide N —` prefix removed.",
        "- Lab-navigation sentences (browser-lab clicks, `iverilog -t null`) were",
        "  removed; media/file tables and images were dropped.",
        "- Near-duplicate sections (8-gram Jaccard > 0.8) were removed.",
        "- Chunks matching a VerilogEval reference/prompt above the decontamination",
        "  threshold were removed.",
        "",
        "## Chunks by module",
        "",
        "| Module | Chunks | Source files |",
        "|---|---|---|",
    ]
    for module in sorted(by_module):
        files = sorted({c["source_path"] for c in by_module[module]})
        lines.append(f"| `{module}` | {len(by_module[module])} | {', '.join(f'`{f}`' for f in files)} |")
    lines += [
        "",
        "## Attribution",
        "",
        "Copyright (c) The learn_verilog contributors. Licensed under CC BY 4.0.",
        "See `NOTICE` and `LICENSE-learn_verilog` in this directory.",
        "",
        "## Build statistics",
        "",
        f"- chunks: {len(chunks)}",
        f"- modules: {len(by_module)}",
        f"- exact/near duplicates removed: {dropped.get('dedupe', 0)}",
        f"- contamination hits removed: {len(dropped.get('decontam', []))}",
        "",
    ]
    (out_dir / "SOURCES.md").write_text("\n".join(lines), encoding="utf-8")


def _write_notice(out_dir: Path, commit: str) -> None:
    text = f"""learn_verilog corpus
====================

Source: https://github.com/{REPO}
Commit: {commit}
Licence: Creative Commons Attribution 4.0 International (CC BY 4.0)
         https://creativecommons.org/licenses/by/4.0/

Copyright (c) The learn_verilog contributors.

Modifications for this project: text files were split into sections, lab
navigation and media references were removed, near-duplicates were dropped,
and chunks were filtered against the VerilogEval benchmark. See SOURCES.md
for the per-module provenance table.
"""
    (out_dir / "NOTICE").write_text(text, encoding="utf-8")


def build(
    src_dir: Path | None = None,
    out_dir: Path | None = None,
    decontam: bool = True,
    quiet: bool = False,
) -> dict:
    src_dir = Path(src_dir or _latest_src())
    out_dir = Path(out_dir or KB_DIR)
    fetch_manifest = json.loads((src_dir / "manifest.json").read_text(encoding="utf-8"))
    commit = fetch_manifest["commit"]

    chunks = collect(src_dir, commit)
    before = len(chunks)
    chunks, dupes = dedupe(chunks)

    decon_hits: list[dict] = []
    if decontam:
        refs, prompts = load_eval_corpus()
        chunks, decon_hits = decontaminate(chunks, refs, prompts)

    out_dir.mkdir(parents=True, exist_ok=True)
    chunks_path = out_dir / "chunks.jsonl"
    with open(chunks_path, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    kb_hash = hashlib.sha256(chunks_path.read_bytes()).hexdigest()

    manifest = {
        "repo": REPO,
        "commit": commit,
        "license": LICENSE,
        "source_url": fetch_manifest["source_url"],
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "chunks": len(chunks),
        "tokens_est_total": sum(tokens(c["text"]) for c in chunks),
        "modules": len({c["module"] for c in chunks}),
        "kinds": dict(Counter(c["kind"] for c in chunks)),
        "dedupe_removed": dupes,
        "decontam_removed": decon_hits,
        "kb_hash": kb_hash,
        "files": fetch_manifest.get("files", []),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    _write_sources(out_dir, chunks, commit, {"dedupe": dupes, "decontam": decon_hits})
    _write_notice(out_dir, commit)
    lic = src_dir / "LICENSE"
    if lic.exists():
        shutil.copyfile(lic, out_dir / "LICENSE-learn_verilog")

    if not quiet:
        print(
            f"[kb] {before} raw -> {len(chunks)} chunks "
            f"({dupes} dupes, {len(decon_hits)} decontam) from {commit[:12]}"
        )
        print(f"[kb] ~tokens={manifest['tokens_est_total']} kinds={manifest['kinds']}")
        print(f"[kb] hash={kb_hash[:16]} -> {out_dir}")
    return manifest


def _latest_src() -> Path:
    root = KB_SRC / "learn_verilog"
    candidates = sorted(root.glob("*/manifest.json")) if root.exists() else []
    if not candidates:
        raise SystemExit("[kb] no fetched corpus; run `vrag kb-fetch` first")
    return candidates[-1].parent


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="build the learn_verilog KB")
    ap.add_argument("--src", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-decontam", action="store_true")
    a = ap.parse_args(argv)
    build(
        Path(a.src) if a.src else None,
        Path(a.out) if a.out else None,
        decontam=not a.no_decontam,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
