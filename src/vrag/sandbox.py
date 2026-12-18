"""Sandboxed iverilog/vvp execution.

Generated Verilog is untrusted input: it can hang or flood stdout. Every run is
a subprocess in a temp dir with a hard timeout and its own process group, so a
stuck `vvp` is killed together with any children.

We deliberately avoid `preexec_fn` + rlimits: it is unsafe when called from a
thread pool (reward computation is threaded), and can deadlock. The timeout is
the primary guard; on Kaggle/Colab the container adds the memory guard.
"""
from __future__ import annotations

import os
import pathlib
import signal
import subprocess
import tempfile
from dataclasses import dataclass

from .paths import tool

PASS = "pass"
COMPILE_ERROR = "compile_error"
SIM_ERROR = "sim_error"
TIMEOUT = "timeout"
FUNCTIONAL_FAIL = "functional_fail"
ALL_X = "all_x"


@dataclass
class SimResult:
    status: str
    log: str = ""

    @property
    def ok(self) -> bool:
        return self.status == PASS


def _run(cmd: list[str], cwd: str, timeout: float) -> tuple[int, str, bool]:
    """Run cmd in its own session; kill the whole group on timeout."""
    p = subprocess.Popen(
        cmd,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    try:
        out, _ = p.communicate(timeout=timeout)
        return p.returncode, out or "", False
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(p.pid), signal.SIGKILL)
        except ProcessLookupError:
            pass
        out, _ = p.communicate()
        return -9, out or "", True


def compile_and_run(
    files: dict[str, str],
    *,
    timeout: float = 15.0,
) -> tuple[bool, str, bool]:
    """Compile + simulate. Returns (compiled, log, timed_out)."""
    with tempfile.TemporaryDirectory(prefix="vrag_") as d:
        for name, src in files.items():
            pathlib.Path(d, name).write_text(src)
        names = list(files)

        rc, log, to = _run([tool("iverilog"), "-g2012", "-o", "simv", *names], d, timeout)
        if to:
            return False, "compile timeout", True
        if rc != 0:
            return False, log[-3000:], False

        rc, log, to = _run([tool("vvp"), "simv"], d, timeout)
        if to:
            return True, "sim timeout", True
        return True, log[-4000:], False


def run_differential(files: dict[str, str], **kw) -> SimResult:
    """Run a tbgen differential testbench and interpret its markers."""
    compiled, log, timed_out = compile_and_run(files, **kw)
    if timed_out:
        return SimResult(TIMEOUT, log)
    if not compiled:
        return SimResult(COMPILE_ERROR, log)
    if "TIMEOUT" in log:
        return SimResult(TIMEOUT, log)
    if "FAIL all_x" in log:
        return SimResult(ALL_X, log)
    if "PASS" in log:
        return SimResult(PASS, log)
    if "MISMATCH" in log or "FAIL" in log:
        return SimResult(FUNCTIONAL_FAIL, log)
    return SimResult(SIM_ERROR, log)


def run_verilogeval(files: dict[str, str], **kw) -> SimResult:
    """Run a VerilogEval v2 testbench (prints 'Mismatches: N in M samples').

    The official pass criterion is N == 0. Some testbenches also print their own
    "TIMEOUT" guard at #1000000 ps after the stimulus has already finished, so we
    must read the mismatch line first and only fall back to the timeout marker.
    """
    compiled, log, timed_out = compile_and_run(files, **kw)
    if timed_out:
        return SimResult(TIMEOUT, log)
    if not compiled:
        return SimResult(COMPILE_ERROR, log)
    for line in log.splitlines():
        if line.startswith("Mismatches:"):
            # "Mismatches: 0 in 20 samples"
            parts = line.split()
            try:
                n_err, n_samples = int(parts[1]), int(parts[3])
            except (IndexError, ValueError):
                break
            if n_samples == 0:
                return SimResult(SIM_ERROR, log)
            return SimResult(PASS if n_err == 0 else FUNCTIONAL_FAIL, log)
    if "TIMEOUT" in log:
        return SimResult(TIMEOUT, log)
    return SimResult(SIM_ERROR, log)
