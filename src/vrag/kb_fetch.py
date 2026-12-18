"""Fetch the CC BY 4.0 `learn_verilog` corpus at a pinned commit.

The upstream repository is ~149 MB, almost all of it audio/video/slides. We
only need the text: module READMEs, lecture transcripts, Verilog examples and
the licence. Downloading individual raw files keeps the corpus small and makes
the provenance (repo + commit + path) exact.

    python -m vrag.kb_fetch                 # latest main, then cache it
    python -m vrag.kb_fetch --sha <commit>  # reproducible build
    python -m vrag.kb_fetch --list          # show what would be downloaded

Files land in `data/kb_src/learn_verilog/<sha>/` with a `manifest.json` that
records the commit, licence, file hashes and byte counts. Re-running with the
same SHA is a no-op unless `--force` is passed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import ssl
import time
import urllib.error
import urllib.request
from pathlib import Path

from .paths import KB_SRC

REPO = "universal-verification-methodology/learn_verilog"
LICENSE = "CC-BY-4.0"
API = "https://api.github.com/repos/{repo}"
RAW = "https://raw.githubusercontent.com/{repo}/{sha}/{path}"


def _ssl_context():
    """Python.org builds on macOS ship without a CA bundle; reuse the system one."""
    for cafile in ("/etc/ssl/cert.pem", "/usr/local/etc/openssl/cert.pem"):
        if Path(cafile).exists():
            return ssl.create_default_context(cafile=cafile)
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def _get(url: str, timeout: float = 60.0) -> bytes:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "vrag-kb-fetch/1.0",
            "Accept": "application/vnd.github+json",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout, context=_ssl_context()) as r:
        return r.read()


def head_sha(repo: str = REPO) -> str:
    data = json.loads(_get(API.format(repo=repo) + "/commits/main"))
    return data["sha"]


def list_files(repo: str = REPO, sha: str | None = None) -> list[dict]:
    sha = sha or head_sha(repo)
    data = json.loads(_get(f"{API.format(repo=repo)}/git/trees/{sha}?recursive=1"))
    if data.get("truncated"):
        raise RuntimeError("GitHub tree listing was truncated; pin a smaller SHA")
    return [x for x in data.get("tree", []) if x.get("type") == "blob"]


def select(path: str) -> bool:
    """Keep only text that can become retrieval content."""
    if path == "LICENSE":
        return True
    if path.startswith("docs/") and path.endswith(".md"):
        return True
    parts = path.split("/")
    if len(parts) < 2 or not parts[0].startswith("module"):
        return False
    name = parts[-1]
    if name in {"README.md", "transcript.md"}:
        return True
    return path.endswith(".v") and "examples" in parts


def fetch(
    sha: str | None = None,
    out_root: Path | None = None,
    repo: str = REPO,
    force: bool = False,
    quiet: bool = False,
) -> Path:
    sha = sha or head_sha(repo)
    dest = Path(out_root or KB_SRC) / "learn_verilog" / sha
    manifest_path = dest / "manifest.json"
    if manifest_path.exists() and not force:
        if not quiet:
            print(f"[kb-fetch] cached {sha[:12]} -> {dest}")
        return dest

    files = [x for x in list_files(repo, sha) if select(x["path"])]
    if not quiet:
        print(f"[kb-fetch] {repo} @ {sha[:12]}: {len(files)} text files")

    records = []
    for i, f in enumerate(files, 1):
        path = f["path"]
        blob = _get(RAW.format(repo=repo, sha=sha, path=path))
        target = dest / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(blob)
        records.append(
            {
                "path": path,
                "sha256": hashlib.sha256(blob).hexdigest(),
                "bytes": len(blob),
            }
        )
        if not quiet and (i == len(files) or i % 20 == 0):
            print(f"[kb-fetch] {i}/{len(files)} files")

    manifest = {
        "repo": repo,
        "commit": sha,
        "license": LICENSE,
        "source_url": f"https://github.com/{repo}/tree/{sha}",
        "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "files": records,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if not quiet:
        total = sum(r["bytes"] for r in records)
        print(f"[kb-fetch] {len(records)} files / {total/1024:.1f} KiB -> {dest}")
    return dest


def latest_manifest(out_root: Path | None = None) -> dict | None:
    root = Path(out_root or KB_SRC) / "learn_verilog"
    candidates = sorted(root.glob("*/manifest.json")) if root.exists() else []
    if not candidates:
        return None
    return json.loads(candidates[-1].read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="fetch the learn_verilog corpus")
    ap.add_argument("--sha", default=None, help="commit to fetch (default: main)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--list", action="store_true", help="list selected files and exit")
    a = ap.parse_args(argv)

    if a.list:
        sha = a.sha or head_sha()
        files = [x["path"] for x in list_files(sha=sha) if select(x["path"])]
        print(f"{len(files)} files @ {sha}")
        for p in files:
            print(p)
        return 0

    fetch(a.sha, Path(a.out) if a.out else None, force=a.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
