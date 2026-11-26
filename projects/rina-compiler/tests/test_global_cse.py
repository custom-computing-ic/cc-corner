"""Tests for the Arch-IR global CSE rewrite (hash-cons value-equivalent scalars).

Same load-bearing property as fusion: bit-exactness. Every functional test
compares ``evaluate_arch`` before and after for exact equality, and the pass is
framework-gated (``ARCH_IR.optimize`` revalidates conformance). Special
attention to the parallel-edge guard: HGraph cannot represent a binary op that
reads one vertex on both ports, so an ``a+a`` twin must be left un-merged
rather than produce an illegal graph.
"""
from __future__ import annotations

import numpy as np
from heterograph import HGraph
from ir.framework import stamp

from ir.arch import ARCH_IR
from lower.nn_to_op import LOWER_NN_TO_OP
from lower.op_to_arch import LOWER_OP_TO_ARCH
from emit.alkaid import evaluate_arch


def _q(signed: bool, int_bits: int, frac_bits: int) -> dict:
    return {"signed": signed, "int_bits": int_bits, "frac_bits": frac_bits}


def _n_inputs(g: HGraph) -> int:
    return sum(1 for v in g.vertices if g.pmap[v].get("_type") == "Input")


def _eval_many(g: HGraph, n_trials: int = 64, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = _n_inputs(g)
    return np.stack([evaluate_arch(g, np.round(rng.uniform(-3, 3, n) * 16) / 16)
                     for _ in range(n_trials)])


def _counts(g: HGraph) -> dict:
    return ARCH_IR.analyze("op_counts", g).metrics["op_counts"]


class _B:
    """Tiny Arch-IR graph builder."""
    def __init__(self) -> None:
        self.g = HGraph()

    def v(self, **props) -> int:
        vid = self.g.add_vx()
        props["_type"] = props.pop("op_type")
        self.g.pmap[vid] = {**props, "provenance": None}
        return vid

    def e(self, s: int, t: int, port: int | None = None) -> None:
        self.g.add_edge(s, t)
        if port is not None:
            self.g.pmap[(s, t)] = {"port": port}

    def finish(self, outputs: list[int], n_in: int) -> HGraph:
        self.g.pmap["arch"] = {"spec_version": 0, "inp_shifts": [0] * n_in,
                           "outputs": [{"vertex_id": o, "shift": 0, "neg": False}
                                       for o in outputs]}
        stamp(self.g, ARCH_IR)
        assert ARCH_IR.validate(self.g).ok, ARCH_IR.validate(self.g)
        return self.g


# ---------- controlled graphs -----------------------------------------------

def test_dedups_identical_consts() -> None:
    b = _B()
    x0 = b.v(op_type="Input", buf_idx=0, qint=_q(True, 4, 4))
    x1 = b.v(op_type="Input", buf_idx=1, qint=_q(True, 4, 4))
    c0 = b.v(op_type="Const", value=0.25, qint=_q(False, 1, 2))
    c1 = b.v(op_type="Const", value=0.25, qint=_q(False, 1, 2))   # identical
    s0 = b.v(op_type="AddSub", sign=1, shift=0, qint=_q(True, 25, 8))
    s1 = b.v(op_type="AddSub", sign=1, shift=0, qint=_q(True, 25, 8))
    b.e(x0, s0, 0); b.e(c0, s0, 1)
    b.e(x1, s1, 0); b.e(c1, s1, 1)
    g = b.finish([s0, s1], n_in=2)

    h = ARCH_IR.optimize("global_cse", g)
    assert _counts(h).get("Const", 0) == 1          # the two Consts merged
    assert _counts(h).get("AddSub", 0) == 2         # distinct inputs -> not merged
    np.testing.assert_array_equal(_eval_many(g), _eval_many(h))


def test_dedups_identical_subexpressions_and_remaps_outputs() -> None:
    b = _B()
    x0 = b.v(op_type="Input", buf_idx=0, qint=_q(True, 4, 4))
    c0 = b.v(op_type="Const", value=0.5, qint=_q(False, 1, 1))
    c1 = b.v(op_type="Const", value=0.5, qint=_q(False, 1, 1))
    t0 = b.v(op_type="AddSub", sign=1, shift=0, qint=_q(True, 25, 8))
    t1 = b.v(op_type="AddSub", sign=1, shift=0, qint=_q(True, 25, 8))
    b.e(x0, t0, 0); b.e(c0, t0, 1)
    b.e(x0, t1, 0); b.e(c1, t1, 1)
    g = b.finish([t0, t1], n_in=1)                   # both outputs = x0 + 0.5

    pot = ARCH_IR.analyze("cse_potential", g).metrics
    assert pot["duplicate_vertices"] == 2            # c1 and t1 are redundant

    h = ARCH_IR.optimize("global_cse", g)
    assert len(h.vertices) == 3                      # x0, one Const, one AddSub
    outs = [p["vertex_id"] for p in h.pmap["arch"]["outputs"]]
    assert outs[0] == outs[1]                        # both outputs remapped to the rep
    np.testing.assert_array_equal(_eval_many(g), _eval_many(h))


def test_parallel_edge_guard_on_twin_operands() -> None:
    """z = (x0+c) + (x0+c) with the two identical subtrees as separate vertices.
    CSE must NOT collapse them onto z's single input slot (no parallel edges);
    z stays a valid 2-input AddSub and the result is bit-exact."""
    b = _B()
    x0 = b.v(op_type="Input", buf_idx=0, qint=_q(True, 4, 4))
    c = b.v(op_type="Const", value=0.25, qint=_q(False, 1, 2))
    ta = b.v(op_type="AddSub", sign=1, shift=0, qint=_q(True, 25, 8))
    tb = b.v(op_type="AddSub", sign=1, shift=0, qint=_q(True, 25, 8))
    z = b.v(op_type="AddSub", sign=1, shift=0, qint=_q(True, 26, 8))
    b.e(x0, ta, 0); b.e(c, ta, 1)
    b.e(x0, tb, 0); b.e(c, tb, 1)
    b.e(ta, z, 0); b.e(tb, z, 1)
    g = b.finish([z], n_in=1)

    h = ARCH_IR.optimize("global_cse", g)            # must not raise / must conform
    zc = [v for v in h.vertices if h.pmap[v]["_type"] == "AddSub"
          and len(h.in_vx(v)) == 2 and sorted(
              h.pmap[(u, v)]["port"] for u in h.in_vx(v)) == [0, 1]]
    # z survives with two distinct operands (the twin was kept, not collapsed)
    assert any(len(set(h.in_vx(v))) == 2 for v in zc)
    np.testing.assert_array_equal(_eval_many(g), _eval_many(h))


def test_does_not_merge_across_different_qint() -> None:
    b = _B()
    x0 = b.v(op_type="Input", buf_idx=0, qint=_q(True, 4, 4))
    q0 = b.v(op_type="Quantize", negate=False, qint=_q(True, 4, 2))
    q1 = b.v(op_type="Quantize", negate=False, qint=_q(True, 4, 3))   # finer grid
    b.e(x0, q0); b.e(x0, q1)
    g = b.finish([q0, q1], n_in=1)

    h = ARCH_IR.optimize("global_cse", g)
    assert _counts(h).get("Quantize", 0) == 2        # different qint -> distinct value
    np.testing.assert_array_equal(_eval_many(g), _eval_many(h))


# ---------- end-to-end on the lowered JEDI graph ----------------------------

def test_end_to_end_jedi_bit_exact(jedi_nn_graph) -> None:
    g_arch = LOWER_OP_TO_ARCH.run(LOWER_NN_TO_OP.run(jedi_nn_graph))
    pot = ARCH_IR.analyze("cse_potential", g_arch).metrics
    assert pot["duplicate_vertices"] > 0

    h = ARCH_IR.optimize("global_cse", g_arch)
    assert len(h.vertices) < len(g_arch.vertices)
    np.testing.assert_array_equal(_eval_many(g_arch), _eval_many(h))


def test_idempotent(jedi_nn_graph) -> None:
    g_arch = LOWER_OP_TO_ARCH.run(LOWER_NN_TO_OP.run(jedi_nn_graph))
    h1 = ARCH_IR.optimize("global_cse", g_arch)
    h2 = ARCH_IR.optimize("global_cse", h1)
    assert _counts(h1) == _counts(h2)
    np.testing.assert_array_equal(_eval_many(h1), _eval_many(h2))


def test_composes_with_const_fusion(jedi_nn_graph) -> None:
    """fuse_const_add then global_cse: both gated, jointly bit-exact."""
    g_arch = LOWER_OP_TO_ARCH.run(LOWER_NN_TO_OP.run(jedi_nn_graph))
    fused = ARCH_IR.optimize("fuse_const_add", g_arch)
    both = ARCH_IR.optimize("global_cse", fused)
    assert len(both.vertices) <= len(fused.vertices)
    np.testing.assert_array_equal(_eval_many(g_arch), _eval_many(both))
