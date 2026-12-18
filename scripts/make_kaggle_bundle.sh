#!/usr/bin/env bash
# Build and upload the two *private* Kaggle Datasets used by the GPU sessions:
#
#   <user>/vrag-code   ~0.4 MB  src, configs, scripts, tests, docs
#   <user>/vrag-data   ~450 MB  SFT parquets, KB, VerilogEval harness
#
# Two datasets because a one-line code fix then costs a 0.4 MB upload instead of
# 450 MB. Each dataset is a single zip because the Kaggle CLI default
# (`--dir-mode skip`) silently drops every subdirectory, and `--dir-mode zip`
# would upload `src.zip`, `data.zip`, ... instead of one usable archive.
#
# Usage:
#   bash scripts/make_kaggle_bundle.sh                  # both datasets, private
#   bash scripts/make_kaggle_bundle.sh --only code       # after a code change
#   bash scripts/make_kaggle_bundle.sh --only data       # after rebuilding parquets
#   bash scripts/make_kaggle_bundle.sh --no-upload       # build the zips only
#   bash scripts/make_kaggle_bundle.sh --single --dataset-id me/vrag-bundle
#   bash scripts/make_kaggle_bundle.sh --include-codev   # + 2.1 GB raw jsonl
#
# Env overrides:
#   KAGGLE_CODE_DATASET_ID  owner/slug (default: $KAGGLE_USERNAME/vrag-code)
#   KAGGLE_DATA_DATASET_ID  owner/slug (default: $KAGGLE_USERNAME/vrag-data)
#   KAGGLE_DATASET_ID       owner/slug for --single mode
#   VRAG_BUNDLE_DIR         staging dir (default: ~/kaggle_bundle)
#   PYTHON                  interpreter for pip/kaggle (default: .venv/bin/python)
#
# Kaggle credentials: ~/.kaggle/kaggle.json (or KAGGLE_USERNAME/KAGGLE_KEY).
# Datasets are private by default; this script never passes --public.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"

ONLY="both"
SINGLE=0
DATASET_ID="${KAGGLE_DATASET_ID:-}"
CODE_ID="${KAGGLE_CODE_DATASET_ID:-}"
DATA_ID="${KAGGLE_DATA_DATASET_ID:-}"
CODE_TITLE="vrag code"
DATA_TITLE="vrag data"
TITLE="vrag bundle"
BUNDLE_DIR="${VRAG_BUNDLE_DIR:-$HOME/kaggle_bundle}"
UPLOAD=1
ALLOW_MISSING=0
INCLUDE_CODEV=0
MESSAGE="vrag bundle $(date -u +%Y-%m-%dT%H:%MZ)"

usage() {
  awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"
}

while [ $# -gt 0 ]; do
  case "$1" in
    --only)        ONLY="${2:?--only needs code|data|both}"; shift 2 ;;
    --dataset-id)  DATASET_ID="${2:?--dataset-id needs owner/slug}"; SINGLE=1; shift 2 ;;
    --single)      SINGLE=1; shift ;;
    --code-dataset-id) CODE_ID="${2:?--code-dataset-id needs owner/slug}"; shift 2 ;;
    --data-dataset-id) DATA_ID="${2:?--data-dataset-id needs owner/slug}"; shift 2 ;;
    --title)       TITLE="${2:?--title needs a value}"; shift 2 ;;
    --code-title)  CODE_TITLE="${2:?--code-title needs a value}"; shift 2 ;;
    --data-title)  DATA_TITLE="${2:?--data-title needs a value}"; shift 2 ;;
    --out-dir)     BUNDLE_DIR="${2:?--out-dir needs a value}"; shift 2 ;;
    --no-upload)   UPLOAD=0; shift ;;
    --no-data)     ONLY="code"; shift ;;
    --allow-missing-data) ALLOW_MISSING=1; shift ;;
    --include-codev) INCLUDE_CODEV=1; shift ;;
    -h|--help)     usage; exit 0 ;;
    *) echo "[bundle] unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

case "$ONLY" in
  both|code|data) ;;
  *) echo "[bundle] --only must be code, data or both (got: $ONLY)" >&2; exit 2 ;;
esac
[ "$SINGLE" = 0 ] || ONLY="both"

# --- interpreter + kaggle dependency -----------------------------------------
if [ -n "${PYTHON:-}" ]; then
  PY="$PYTHON"
elif [ -x "$ROOT/.venv/bin/python" ]; then
  PY="$ROOT/.venv/bin/python"
else
  PY="$(command -v python3 || true)"
fi
[ -n "$PY" ] || { echo "[bundle] python3 not found; set PYTHON=..." >&2; exit 1; }

if ! "$PY" -c 'import kaggle' >/dev/null 2>&1; then
  # kaggle 2.2.5 imports `six` without declaring it, so install it explicitly.
  echo "[bundle] kaggle CLI missing/broken -> installing with $PY -m pip"
  "$PY" -m pip install -q --upgrade kaggle six
fi
if ! "$PY" -c 'import kaggle' >/dev/null 2>&1; then
  echo "[bundle] kaggle import still fails:" >&2
  "$PY" -c 'import kaggle' || true
  exit 1
fi
KAGGLE_VERSION="$("$PY" -c 'import kaggle; print(kaggle.__version__)' 2>/dev/null | tail -n 1)"

# --- credentials + dataset ids ------------------------------------------------
KAGGLE_JSON="${KAGGLE_CONFIG_DIR:-$HOME/.kaggle}/kaggle.json"
if [ -z "${KAGGLE_USERNAME:-}" ] && [ ! -f "$KAGGLE_JSON" ]; then
  cat >&2 <<EOF
[bundle] Kaggle credentials not found.
  1. https://www.kaggle.com/settings/account -> "Create New Token"
  2. mkdir -p ~/.kaggle && mv ~/Downloads/kaggle.json ~/.kaggle/
  3. chmod 600 ~/.kaggle/kaggle.json
EOF
  exit 1
fi

USER_NAME="${KAGGLE_USERNAME:-}"
if [ -z "$USER_NAME" ] && [ -f "$KAGGLE_JSON" ]; then
  USER_NAME="$("$PY" - "$KAGGLE_JSON" <<'PY'
import json, sys
try:
    print(json.load(open(sys.argv[1], encoding="utf-8")).get("username", ""))
except Exception:
    print("")
PY
)"
fi

[ -n "$DATASET_ID" ] || DATASET_ID="${USER_NAME:+$USER_NAME/vrag-bundle}"
[ -n "$CODE_ID" ] || CODE_ID="${USER_NAME:+$USER_NAME/vrag-code}"
[ -n "$DATA_ID" ] || DATA_ID="${USER_NAME:+$USER_NAME/vrag-data}"

check_id() {
  local id="$1" slug="${1##*/}" title="$2"
  case "$id" in
    */*) ;;
    *) echo "[bundle] dataset id must be owner/slug, got: $id" >&2; exit 1 ;;
  esac
  [ "${#slug}" -ge 6 ] && [ "${#slug}" -le 50 ] \
    || { echo "[bundle] slug must be 6-50 chars: $slug" >&2; exit 1; }
  case "$slug" in
    *[!a-z0-9-]*) echo "[bundle] slug must be lowercase a-z, 0-9 or '-': $slug" >&2; exit 1 ;;
  esac
  [ "${#title}" -ge 6 ] && [ "${#title}" -le 50 ] \
    || { echo "[bundle] title must be 6-50 chars: $title" >&2; exit 1; }
}

if [ "$SINGLE" = 1 ]; then
  check_id "$DATASET_ID" "$TITLE"
else
  [ "$ONLY" = data ] || check_id "$CODE_ID" "$CODE_TITLE"
  [ "$ONLY" = code ] || check_id "$DATA_ID" "$DATA_TITLE"
fi

# --- staging dirs ------------------------------------------------------------
mkdir -p "$BUNDLE_DIR"
BUNDLE_DIR="$(cd "$BUNDLE_DIR" && pwd)"
case "$BUNDLE_DIR" in
  "$ROOT"/*) echo "[bundle] --out-dir must be outside the repo ($ROOT)" >&2; exit 1 ;;
esac

CODE_STAGE="$BUNDLE_DIR/code/project"
CODE_UPLOAD="$BUNDLE_DIR/code/upload"
DATA_STAGE="$BUNDLE_DIR/data/project"
DATA_UPLOAD="$BUNDLE_DIR/data/upload"
SINGLE_STAGE="$BUNDLE_DIR/single/project"
SINGLE_UPLOAD="$BUNDLE_DIR/single/upload"
rm -rf "$BUNDLE_DIR/code" "$BUNDLE_DIR/data" "$BUNDLE_DIR/single"
mkdir -p "$CODE_STAGE" "$CODE_UPLOAD" "$DATA_STAGE" "$DATA_UPLOAD" \
         "$SINGLE_STAGE" "$SINGLE_UPLOAD"

# --- rsync -------------------------------------------------------------------
COMMON_EXCLUDES=(
  --exclude '.venv'
  --exclude 'runs'
  --exclude '.git'
  --exclude '__pycache__'
  --exclude '*.pyc'
  --exclude '.pytest_cache'
  --exclude '.DS_Store'
  --exclude 'env.txt'
  --exclude 'repo.txt'
  --exclude '*.log'
  --exclude '*.egg-info'
  --exclude 'wandb'
  --exclude 'unsloth_compiled_cache'
  --exclude 'data/kb_src'
  --exclude 'third_party/iverilog12'
)

# Code dataset: everything except the (large, separately uploaded) data.
# NOTE the leading slash: a bare `--exclude 'data'` also matches
# `src/vrag/data/` at any depth, which silently shipped a code dataset without
# the data-preparation package (sft-prep/inspect/data-audit/grpo-prep all fail
# with ModuleNotFoundError on Kaggle).
CODE_EXCLUDES=(
  "${COMMON_EXCLUDES[@]}"
  --exclude '/data'
  --exclude '/third_party'
)

# Data dataset: a whitelist, so a stray 2 GB artefact never sneaks in.
DATA_INCLUDES=(
  --exclude '/third_party/verilog-eval/.git/'
  --include '/data/'
  --include '/data/kb/'
  --include '/data/kb/**'
  --include '/data/kb_labels.md'
  --include '/data/kb_labels.json'
  --include '/data/kb_index.json'
  --include '/data/sft_code_only.parquet'
  --include '/data/sft_cot.parquet'
  --include '/data/sft_cot_strat12k.parquet'
  --include '/data/sft_*.stats.json'
  --include '/data/contamination.json'
  --include '/data/contamination.md'
  --include '/data/grpo_train.parquet'
  --include '/data/grpo_val.parquet'
  --include '/third_party/'
  --include '/third_party/verilog-eval/'
  --include '/third_party/verilog-eval/**'
)
if [ "$INCLUDE_CODEV" = 1 ]; then
  DATA_INCLUDES+=(
    --include '/data/codev_r1/'
    --include '/data/codev_r1/**'
  )
fi
DATA_INCLUDES+=(--exclude '*')

build_code() {
  echo "[bundle] rsync code -> $CODE_STAGE"
  rsync -a --delete "${CODE_EXCLUDES[@]}" "$ROOT/" "$CODE_STAGE/"
  ( cd "$CODE_STAGE" && zip -r -q -X "$CODE_UPLOAD/vrag-code.zip" . )
}

build_data() {
  echo "[bundle] rsync data -> $DATA_STAGE"
  rsync -a --delete "${DATA_INCLUDES[@]}" "$ROOT/" "$DATA_STAGE/"

  if [ "$INCLUDE_CODEV" = 0 ] && [ "$ALLOW_MISSING" = 0 ]; then
    missing=0
    for f in \
      data/sft_code_only.parquet \
      data/sft_cot.parquet \
      data/sft_cot_strat12k.parquet \
      data/kb/chunks.jsonl
    do
      if [ ! -f "$DATA_STAGE/$f" ]; then
        echo "[bundle] missing $f" >&2
        missing=1
      fi
    done
    if [ ! -d "$DATA_STAGE/third_party/verilog-eval/dataset_spec-to-rtl" ]; then
      echo "[bundle] missing third_party/verilog-eval/dataset_spec-to-rtl" >&2
      missing=1
    fi
    if [ "$missing" = 1 ]; then
      cat >&2 <<'EOF'
[bundle] build the missing artefacts first:
  vrag download
  vrag sft-prep --limit 100000 --max-tokens 2048
  vrag sft-prep --format cot --limit 100000 --max-tokens 8192
  vrag sft-stratify --src data/sft_cot.parquet --per-bucket 3000
  vrag kb-build
(or pass --allow-missing-data to upload a partial bundle)
EOF
      exit 1
    fi
  fi
  ( cd "$DATA_STAGE" && zip -r -q -X "$DATA_UPLOAD/vrag-data.zip" . )
}

build_single() {
  echo "[bundle] rsync single bundle -> $SINGLE_STAGE"
  local excludes=("${COMMON_EXCLUDES[@]}")
  [ "$INCLUDE_CODEV" = 1 ] || excludes+=(--exclude 'data/codev_r1')
  rsync -a --delete "${excludes[@]}" "$ROOT/" "$SINGLE_STAGE/"
  ( cd "$SINGLE_STAGE" && zip -r -q -X "$SINGLE_UPLOAD/vrag-bundle.zip" . )
}

# Guard against the silent-exclude class of bug: the code zip must contain the
# Python data package, and neither zip may leak the other side's tree.
#
# Read each listing into a variable first: with `set -o pipefail`, piping
# `unzip -Z1` into `grep -q` makes grep exit on the first match, unzip dies of
# SIGPIPE (141), and the whole pipeline looks like a failure even on a good zip.
verify_zips() {
  local c="$CODE_UPLOAD/vrag-code.zip" d="$DATA_UPLOAD/vrag-data.zip" listing
  if [ -f "$c" ]; then
    listing="$(unzip -Z1 "$c")"
    grep -qx 'src/vrag/data/audit.py' <<<"$listing" \
      || { echo "[bundle] code zip is missing src/vrag/data/ (rsync exclude bug?)" >&2; exit 1; }
    if grep -qE '^(data|third_party)/' <<<"$listing"; then
      echo "[bundle] code zip must not contain top-level data/ or third_party/" >&2
      exit 1
    fi
    echo "[bundle] verified: code zip has src/vrag/data/, no top-level data/"
  fi
  if [ -f "$d" ]; then
    listing="$(unzip -Z1 "$d")"
    grep -qx 'data/sft_cot_strat12k.parquet' <<<"$listing" \
      || { echo "[bundle] data zip is missing the SFT parquets" >&2; exit 1; }
    if grep -qE '^(src|configs|scripts|tests)/' <<<"$listing"; then
      echo "[bundle] data zip must not contain source code" >&2
      exit 1
    fi
    echo "[bundle] verified: data zip has parquets, no src/"
  fi
}

command -v zip >/dev/null 2>&1 \
  || { echo "[bundle] zip not found (macOS: brew install zip)" >&2; exit 1; }

if [ "$SINGLE" = 1 ]; then
  build_single
else
  [ "$ONLY" = data ] || build_code
  [ "$ONLY" = code ] || build_data
  verify_zips
fi

# --- metadata ----------------------------------------------------------------
write_meta() {
  local id="$1" title="$2" subtitle="$3" description="$4" path="$5"
  DATASET_ID="$id" TITLE="$title" SUBTITLE="$subtitle" DESCRIPTION="$description" \
    META="$path" "$PY" - <<'PY'
import json, os
meta = {
    "title": os.environ["TITLE"],
    "id": os.environ["DATASET_ID"],
    "licenses": [{"name": "CC-BY-4.0"}],
    "subtitle": os.environ["SUBTITLE"],
    "description": os.environ["DESCRIPTION"],
}
with open(os.environ["META"], "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2)
    f.write("\n")
PY
}

if [ "$SINGLE" = 1 ]; then
  write_meta "$DATASET_ID" "$TITLE" \
    "Code, SFT parquets, KB and VerilogEval for COMP 4901B" \
    "Private bundle for the COMP 4901B project: vrag source, code-only/CoT SFT parquets, knowledge base, and VerilogEval harness." \
    "$SINGLE_UPLOAD/dataset-metadata.json"
else
  if [ "$ONLY" != data ]; then
    write_meta "$CODE_ID" "$CODE_TITLE" \
      "vrag source, configs, scripts and tests" \
      "Private code bundle for COMP 4901B: src/vrag, configs, scripts, tests, README/WORK. Pair with the vrag-data dataset (parquets, KB, VerilogEval)." \
      "$CODE_UPLOAD/dataset-metadata.json"
  fi
  if [ "$ONLY" != code ]; then
    write_meta "$DATA_ID" "$DATA_TITLE" \
      "SFT parquets, knowledge base and VerilogEval" \
      "Private data bundle for COMP 4901B: code-only/CoT SFT parquets, 12k stratified CoT subset, attributable learn_verilog KB, and the VerilogEval harness. Pair with the vrag-code dataset." \
      "$DATA_UPLOAD/dataset-metadata.json"
  fi
fi

# --- summary -----------------------------------------------------------------
print_size() {
  if [ -f "$1" ]; then
    echo "[bundle] $(basename "$1") $(du -h "$1" | awk '{print $1}')"
  fi
  return 0
}
if [ "$SINGLE" = 1 ]; then
  print_size "$SINGLE_UPLOAD/vrag-bundle.zip"
else
  print_size "$CODE_UPLOAD/vrag-code.zip"
  print_size "$DATA_UPLOAD/vrag-data.zip"
fi
echo "[bundle] kaggle=$KAGGLE_VERSION"

if [ "$UPLOAD" = 0 ]; then
  echo "[bundle] --no-upload: built under $BUNDLE_DIR"
  exit 0
fi

upload() {
  local id="$1" dir="$2"
  if "$PY" -m kaggle datasets status "$id" >/dev/null 2>&1; then
    echo "[bundle] $id exists -> new private version"
    "$PY" -m kaggle datasets version -p "$dir" -m "$MESSAGE" --keep-tabular
  else
    echo "[bundle] $id -> creating private dataset"
    "$PY" -m kaggle datasets create -p "$dir" --keep-tabular
  fi
}

if [ "$SINGLE" = 1 ]; then
  upload "$DATASET_ID" "$SINGLE_UPLOAD"
else
  [ "$ONLY" = data ] || upload "$CODE_ID" "$CODE_UPLOAD"
  [ "$ONLY" = code ] || upload "$DATA_ID" "$DATA_UPLOAD"
fi

cat <<EOF

[bundle] done.
  code : https://www.kaggle.com/datasets/$CODE_ID
  data : https://www.kaggle.com/datasets/$DATA_ID

Kaggle auto-extracts an uploaded zip, so the mount already contains the tree
(there is no unzip step):

  /kaggle/input/datasets/<user>/vrag-code/   -> src/ configs/ scripts/ tests/
  /kaggle/input/datasets/<user>/vrag-data/   -> data/ third_party/

In the notebook (attach both, then restart the session after a new version):

  mkdir -p /kaggle/working/project
  rsync -a /kaggle/input/datasets/<user>/vrag-code/ /kaggle/working/project/
  ln -sfn /kaggle/input/datasets/<user>/vrag-data/data        /kaggle/working/project/data
  ln -sfn /kaggle/input/datasets/<user>/vrag-data/third_party /kaggle/working/project/third_party
  cd /kaggle/working/project && bash scripts/kaggle_setup.sh

The data mount is read-only: pass --out /kaggle/working/... to commands that
write into data/ (sft-prep, sft-stratify, data-audit, grpo-prep).
EOF
