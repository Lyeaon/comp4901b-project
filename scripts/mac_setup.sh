#!/usr/bin/env bash
# Local macOS setup. Unsloth Core does NOT support Apple Silicon:
# use Unsloth Desktop for real local SFT, and this venv for plumbing tests.
set -euo pipefail

cd "$(dirname "$0")/.."

# --- iverilog v12 (VerilogEval v2 rejects v13) -------------------------------
if ! third_party/iverilog12/bin/iverilog -V >/dev/null 2>&1; then
  echo "Building iverilog v12 into third_party/iverilog12 ..."
  brew install autoconf bison >/dev/null 2>&1 || true
  tmp="$(mktemp -d)"
  git clone -q -b v12-branch --depth 1 https://github.com/steveicarus/iverilog.git "$tmp/iv"
  cd "$tmp/iv"
  sh ./autoconf.sh
  # v12 does not compile on modern macOS without this include
  python3 - <<'EOF'
p = "driver/main.c"
s = open(p).read()
if "mach-o/dyld.h" not in s:
    s = s.replace('# include "config.h"',
                  '# include "config.h"\n# if defined(__APPLE__)\n#  include <mach-o/dyld.h>\n# endif', 1)
    open(p, "w").write(s)
EOF
  export PATH="/opt/homebrew/opt/bison/bin:$PATH"
  ./configure --prefix="$OLDPWD/third_party/iverilog12"
  make -j8 && make install
  cd "$OLDPWD"
fi
third_party/iverilog12/bin/iverilog -V | head -1

# --- python env -------------------------------------------------------------
[ -d .venv ] || python3.11 -m venv .venv
.venv/bin/pip install -q --upgrade pip
.venv/bin/pip install -q -r requirements-mac.txt
.venv/bin/pip install -q -e .

echo
echo "OK. Activate with: source .venv/bin/activate"
echo "Then: vrag smoke doctor"
