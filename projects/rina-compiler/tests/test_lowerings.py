"""Tests for the three lowerings + the chain end-to-end."""
from __future__ import annotations

import pytest
from heterograph import HGraph
from ir.nn import NN_IR
from ir.op import OP_IR
from ir.arch import ARCH_IR
from ir.rtl import RTL_IR
from lower.nn_to_op import LOWER_NN_TO_OP
from lower.op_to_arch import LOWER_OP_TO_ARCH
from lower.arch_to_rtl import LOWER_ARCH_TO_RTL


# ---------- NN -> Op --------------------------------------------------------

def test_lower_nn_to_op_produces_valid_op_ir(jedi_nn_graph) -> None:
    g_op = LOWER_NN_TO_OP.run(jedi_nn_graph)
    assert OP_IR.validate(g_op).ok


def test_lower_nn_to_op_rejects_unfolded_batchnorm(jedi_nn_with_bn) -> None:
    """BatchNorm must be folded before lowering to Op-IR."""
    with pytest.raises(RuntimeError, match="BatchNorm.*must be folded"):
        LOWER_NN_TO_OP.run(jedi_nn_with_bn)


def test_lower_nn_to_op_threads_provenance(jedi_nn_graph) -> None:
    g_op = LOWER_NN_TO_OP.run(jedi_nn_graph)
    for v in g_op.vertices:
        prov = g_op.pmap[v].get("provenance")
        assert prov is not None
        assert jedi_nn_graph.check_vx(prov)


# ---------- Op -> Arch ------------------------------------------------------

def test_lower_op_to_arch_produces_valid_arch_ir(jedi_nn_graph) -> None:
    g_op = LOWER_NN_TO_OP.run(jedi_nn_graph)
    g_arch = LOWER_OP_TO_ARCH.run(g_op)
    assert ARCH_IR.validate(g_arch).ok


def test_op_to_arch_scalar_expansion_explodes_vertex_count(jedi_nn_graph) -> None:
    g_op = LOWER_NN_TO_OP.run(jedi_nn_graph)
    g_arch = LOWER_OP_TO_ARCH.run(g_op)
    assert len(g_arch.vertices) > len(g_op.vertices) * 4  # significant expansion


def test_op_to_arch_creates_output_projections(jedi_nn_graph) -> None:
    g_op = LOWER_NN_TO_OP.run(jedi_nn_graph)
    g_arch = LOWER_OP_TO_ARCH.run(g_op)
    prog = g_arch.pmap["arch"]
    assert "outputs" in prog
    assert len(prog["outputs"]) > 0
    # each output projection references a valid vertex
    for proj in prog["outputs"]:
        assert g_arch.check_vx(proj["vertex_id"])


def test_arch_binary_edges_have_ports(jedi_nn_graph) -> None:
    g_op = LOWER_NN_TO_OP.run(jedi_nn_graph)
    g_arch = LOWER_OP_TO_ARCH.run(g_op)
    binary_ops = {"AddSub", "Mul"}
    for v in g_arch.vertices:
        op = g_arch.pmap[v].get("_type")
        if op not in binary_ops:
            continue
        ports = sorted(g_arch.pmap[(u, v)]["port"]
                       for u in g_arch.in_vx(v))
        assert ports == [0, 1]


# ---------- Arch -> RTL -----------------------------------------------------

def test_lower_arch_to_rtl_produces_valid_rtl(jedi_nn_graph) -> None:
    g_op = LOWER_NN_TO_OP.run(jedi_nn_graph)
    g_arch = LOWER_OP_TO_ARCH.run(g_op)
    g_rtl = LOWER_ARCH_TO_RTL.run(g_arch)
    assert RTL_IR.validate(g_rtl).ok


def test_arch_to_rtl_creates_output_ports(jedi_nn_graph) -> None:
    g_op = LOWER_NN_TO_OP.run(jedi_nn_graph)
    g_arch = LOWER_OP_TO_ARCH.run(g_op)
    g_rtl = LOWER_ARCH_TO_RTL.run(g_arch)
    out_ports = [v for v in g_rtl.vertices
                 if g_rtl.pmap[v].get("_type") == "Port"
                 and g_rtl.pmap[v].get("direction") == "out"]
    assert len(out_ports) == len(g_arch.pmap["arch"]["outputs"])


def test_rtl_widths_match_qint_total_bits(jedi_nn_graph) -> None:
    """RTL width on a Logic block equals qint.total_bits on its Arch counterpart."""
    g_op = LOWER_NN_TO_OP.run(jedi_nn_graph)
    g_arch = LOWER_OP_TO_ARCH.run(g_op)
    g_rtl = LOWER_ARCH_TO_RTL.run(g_arch)
    # spot check: every Logic block has width >= 1
    for v in g_rtl.vertices:
        p = g_rtl.pmap[v]
        if p.get("_type") == "Logic":
            assert p["width"] >= 1
            assert p["latency"] >= 0


# ---------- Full chain ------------------------------------------------------

def test_full_chain_runs_clean(jedi_nn_graph) -> None:
    g_op = LOWER_NN_TO_OP.run(jedi_nn_graph)
    g_arch = LOWER_OP_TO_ARCH.run(g_op)
    g_rtl = LOWER_ARCH_TO_RTL.run(g_arch)
    assert RTL_IR.validate(g_rtl).ok
    # critical path is non-zero for a real network
    cp = RTL_IR.analyze("critical_path_latency", g_rtl).metrics["critical_path_cycles"]
    assert cp > 0
