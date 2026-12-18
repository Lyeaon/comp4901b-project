"""Parser tests for the VerilogEval output format (no iverilog needed)."""
import vrag.sandbox as sb


def _fake(monkeypatch, log):
    monkeypatch.setattr(sb, "compile_and_run", lambda files, **kw: (True, log, False))


def test_pass_when_zero_mismatches(monkeypatch):
    _fake(monkeypatch, "hint\nMismatches: 0 in 20 samples\n")
    assert sb.run_verilogeval({}).status == sb.PASS


def test_fail_when_mismatches(monkeypatch):
    _fake(monkeypatch, "Mismatches: 3 in 20 samples\n")
    assert sb.run_verilogeval({}).status == sb.FUNCTIONAL_FAIL


def test_timeout_marker(monkeypatch):
    _fake(monkeypatch, "TIMEOUT\n")
    assert sb.run_verilogeval({}).status == sb.TIMEOUT


def test_no_marker_is_sim_error(monkeypatch):
    _fake(monkeypatch, "garbage\n")
    assert sb.run_verilogeval({}).status == sb.SIM_ERROR


def test_zero_samples_is_sim_error(monkeypatch):
    _fake(monkeypatch, "Mismatches: 0 in 0 samples\n")
    assert sb.run_verilogeval({}).status == sb.SIM_ERROR


def test_differential_markers(monkeypatch):
    _fake(monkeypatch, "PASS\n")
    assert sb.run_differential({}).status == sb.PASS
    _fake(monkeypatch, "MISMATCH y i=1\nFAIL errors=1\n")
    assert sb.run_differential({}).status == sb.FUNCTIONAL_FAIL
    _fake(monkeypatch, "FAIL all_x\n")
    assert sb.run_differential({}).status == sb.ALL_X
