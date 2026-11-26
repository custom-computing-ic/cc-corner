"""Tests for the Verilog emit step."""
from __future__ import annotations

import re

from lower.nn_to_op import LOWER_NN_TO_OP
from lower.op_to_arch import LOWER_OP_TO_ARCH
from lower.arch_to_rtl import LOWER_ARCH_TO_RTL
from emit.verilog import emit_verilog, emit_verilog_summary


def test_verilog_summary_counts_match_rtl(jedi_nn_graph) -> None:
    g_op = LOWER_NN_TO_OP.run(jedi_nn_graph)
    g_arch = LOWER_OP_TO_ARCH.run(g_op)
    g_rtl = LOWER_ARCH_TO_RTL.run(g_arch)
    summary = emit_verilog_summary(g_rtl)
    assert summary["wires"] == len(g_rtl.edges)
    assert "vertex_counts" in summary


def test_emit_verilog_produces_module_header(jedi_nn_graph) -> None:
    g_op = LOWER_NN_TO_OP.run(jedi_nn_graph)
    g_arch = LOWER_OP_TO_ARCH.run(g_op)
    g_rtl = LOWER_ARCH_TO_RTL.run(g_arch)
    text = emit_verilog(g_rtl, module_name="test_mod")
    assert "module test_mod" in text
    assert "endmodule" in text


def test_emit_verilog_has_input_and_output_ports(jedi_nn_graph) -> None:
    g_op = LOWER_NN_TO_OP.run(jedi_nn_graph)
    g_arch = LOWER_OP_TO_ARCH.run(g_op)
    g_rtl = LOWER_ARCH_TO_RTL.run(g_arch)
    text = emit_verilog(g_rtl)
    assert re.search(r"input\s+wire\s+signed", text)
    assert re.search(r"output\s+wire\s+signed", text)


def test_emit_verilog_contains_compute_assigns(jedi_nn_graph) -> None:
    """At least one mul, one add, and one relu assign should appear."""
    g_op = LOWER_NN_TO_OP.run(jedi_nn_graph)
    g_arch = LOWER_OP_TO_ARCH.run(g_op)
    g_rtl = LOWER_ARCH_TO_RTL.run(g_arch)
    text = emit_verilog(g_rtl)
    assert " * " in text         # mul
    assert " + " in text         # addsub
    assert "?" in text           # relu (ternary)
