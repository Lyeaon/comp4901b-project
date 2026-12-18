"""Unit tests that run without iverilog (pure string generation)."""
from vrag.tbgen import build_tb, mutate, namespace


def test_namespace_renames_all_modules():
    code = "module a(...); endmodule\nmodule helper; endmodule\nhelper u(.x(1));"
    out, tops = namespace(code, "gold_")
    assert "module gold_a" in out and "module gold_helper" in out
    assert "gold_helper u(" in out
    assert tops == ["gold_a", "gold_helper"]


def test_namespace_no_module():
    out, tops = namespace("// nothing here", "gold_")
    assert tops == []


def test_build_tb_combinational():
    meta = {
        "inputs": [{"name": "a", "width": 4}, {"name": "b", "width": 1}],
        "outputs": [{"name": "y", "width": 4}],
        "clocks": [],
        "resets": [],
    }
    tb = build_tb(meta, "gold_top", "dut_top")
    assert "gold_top u_gold(" in tb
    assert "dut_top u_dut(" in tb
    assert "$isunknown(y_g)" in tb
    assert "FAIL all_x" in tb
    assert ".a(a)" in tb and ".y(y_g)" in tb


def test_build_tb_sequential():
    meta = {
        "inputs": [{"name": "clk", "width": 1}, {"name": "rst", "width": 1},
                   {"name": "d", "width": 1}],
        "outputs": [{"name": "q", "width": 1}],
        "clocks": [{"name": "clk", "polarity": 1}],
        "resets": [{"name": "rst", "polarity": 1, "sync": True}],
    }
    tb = build_tb(meta, "gold_top", "dut_top")
    assert "always #5 clk = ~clk;" in tb
    assert "rst = 1;" in tb and "rst = 0;" in tb
    assert "@(negedge clk);" in tb  # drive opposite the sampling edge
    assert "d = $random;" in tb


def test_mutate_changes_something():
    assert mutate("assign y = a + b;") != "assign y = a + b;"
