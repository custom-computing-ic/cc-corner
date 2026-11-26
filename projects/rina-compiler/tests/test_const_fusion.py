"""Tests for the Arch-IR constant-add fusion rewrite (Const + AddSub -> AddConst).

The load-bearing property is *bit-exactness*: fusion must not change any output
value, only the op mix. Every functional test compares ``evaluate_arch`` before
and after fusion for exact array equality. The pass is also gated by the
framework (``ARCH_IR.optimize`` auto-revalidates conformance), and must leave
folds that overflow the 32-bit ALIR payload untouched — correctness over
coverage.
"""
from __future__ import annotations

import numpy as np
import pytest
from heterograph import HGraph
from ir.framework import stamp

from ir.arch import ARCH_IR, rewrite_fuse_const_add, _fold_constant
from ir.op import OP_IR
from ir.nn import NN_IR
from lower.nn_to_op import LOWER_NN_TO_OP
from lower.op_to_arch import LOWER_OP_TO_ARCH
from emit.alkaid import evaluate_arch


def _q(signed: bool, int_bits: int, frac_bits: int) -> dict:
    return {"signed": signed, "int_bits": int_bits, "frac_bits": frac_bits}


def _n_inputs(g: HGraph) -> int:
    return sum(1 for v in g.vertices if g.pmap[v].get("_type") == "Input")


def _eval_many(g: HGraph, n_trials: int = 64, seed: int = 0) -> np.ndarray:
    """Run evaluate_arch on many random on-grid input vectors; stack outputs."""
    rng = np.random.default_rng(seed)
    n = _n_inputs(g)
    outs = []
    for _ in range(n_trials):
        # on the 2^-4 grid, within a safe signed range
        x = np.round(rng.uniform(-3.0, 3.0, size=n) * 16) / 16
        outs.append(evaluate_arch(g, x))
    return np.stack(outs)


def _op_counts(g: HGraph) -> dict:
    return ARCH_IR.analyze("op_counts", g).metrics["op_counts"]


def _find(g: HGraph, op_type: str) -> list[int]:
    """Locate vertices by op_type. Fusion removes vertices and thus compacts
    the id space, so tests must find nodes by type, not by pre-fusion id."""
    return [v for v in g.vertices if g.pmap[v].get("_type") == op_type]


# ---------- controlled Arch-IR graphs ---------------------------------------

def _mk_addsub(const_value: float, out_frac: int, const_qint: dict,
               sign: int = 1, shift: int = 0, const_on_port: int = 1) -> tuple[HGraph, int]:
    """Minimal valid Arch-IR: Input + Const feeding one AddSub, single output.

    ``const_on_port`` chooses which operand is the Const (0 or 1).
    """
    g = HGraph()

    def av(**props) -> int:
        v = g.add_vx()
        props["_type"] = props.pop("op_type")
        g.pmap[v] = {**props, "provenance": None}
        return v

    x = av(op_type="Input", buf_idx=0, qint=_q(True, 4, 4))
    c = av(op_type="Const", value=const_value, qint=const_qint)
    s = av(op_type="AddSub", sign=sign, shift=shift,
           qint=_q(True, 25, out_frac))
    if const_on_port == 1:
        p0, p1 = x, c
    else:
        p0, p1 = c, x
    g.add_edge(p0, s); g.pmap[(p0, s)] = {"port": 0}
    g.add_edge(p1, s); g.pmap[(p1, s)] = {"port": 1}
    g.pmap["arch"] = {"spec_version": 0, "inp_shifts": [0],
                  "outputs": [{"vertex_id": s, "shift": 0, "neg": False}]}
    stamp(g, ARCH_IR)
    assert ARCH_IR.validate(g).ok
    return g, s


# ---------- _fold_constant arithmetic ---------------------------------------

def test_fold_constant_exact_dyadic() -> None:
    # 0.25 added, output on the 2^-8 grid -> 0.25 * 256 = 64 steps
    assert _fold_constant(0.25, sign=1, shift=0, out_frac=8) == 64
    # sign folds in
    assert _fold_constant(0.25, sign=-1, shift=0, out_frac=8) == -64
    # shift folds in: 0.25 * 2^2 = 1.0 -> 256 steps
    assert _fold_constant(0.25, sign=1, shift=2, out_frac=8) == 256


def test_fold_constant_rejects_non_integer() -> None:
    # 1/16 with only 2 output frac bits is not an integer number of steps
    assert _fold_constant(1.0 / 16.0, sign=1, shift=0, out_frac=2) is None


def test_fold_constant_rejects_overflow() -> None:
    # a coarse round-half offset (2^20) shifted onto a fine grid overflows int32
    assert _fold_constant(2.0 ** 20, sign=1, shift=0, out_frac=15) is None


# ---------- fusion on controlled graphs -------------------------------------

def test_fuses_port1_const_bit_exact() -> None:
    g, _ = _mk_addsub(0.25, out_frac=8, const_qint=_q(False, 1, 2))
    before = _op_counts(g)
    h = ARCH_IR.optimize("fuse_const_add", g)
    after = _op_counts(h)

    addconsts = _find(h, "AddConst")
    assert len(addconsts) == 1
    assert h.pmap[addconsts[0]]["constant"] == 64
    assert after.get("AddSub", 0) == before["AddSub"] - 1
    assert after.get("AddConst", 0) == 1
    assert "Const" not in after                     # dead Const removed
    np.testing.assert_array_equal(_eval_many(g), _eval_many(h))


def test_fuses_port0_const_plain_add() -> None:
    g, _ = _mk_addsub(0.5, out_frac=8, const_qint=_q(False, 1, 1),
                      sign=1, shift=0, const_on_port=0)
    h = ARCH_IR.optimize("fuse_const_add", g)
    addconsts = _find(h, "AddConst")
    assert len(addconsts) == 1
    assert h.pmap[addconsts[0]]["constant"] == 128        # 0.5 * 256
    np.testing.assert_array_equal(_eval_many(g), _eval_many(h))


def test_does_not_fuse_port0_const_with_negative_sign() -> None:
    # c - x cannot be expressed as x + constant; must stay AddSub
    g, _ = _mk_addsub(0.5, out_frac=8, const_qint=_q(False, 1, 1),
                      sign=-1, shift=0, const_on_port=0)
    h = ARCH_IR.optimize("fuse_const_add", g)
    assert _find(h, "AddSub") and not _find(h, "AddConst")


def test_does_not_fuse_on_overflow() -> None:
    g, _ = _mk_addsub(2.0 ** 20, out_frac=15, const_qint=_q(False, 21, 0))
    h = ARCH_IR.optimize("fuse_const_add", g)
    assert _find(h, "AddSub") and not _find(h, "AddConst")   # left untouched


def test_shared_const_kept_alive() -> None:
    """A Const feeding two AddSubs is fused at both, and only removed when
    both edges are gone."""
    g = HGraph()

    def av(**props) -> int:
        v = g.add_vx()
        props["_type"] = props.pop("op_type")
        g.pmap[v] = {**props, "provenance": None}
        return v

    x0 = av(op_type="Input", buf_idx=0, qint=_q(True, 4, 4))
    x1 = av(op_type="Input", buf_idx=1, qint=_q(True, 4, 4))
    c = av(op_type="Const", value=0.25, qint=_q(False, 1, 2))
    s0 = av(op_type="AddSub", sign=1, shift=0, qint=_q(True, 25, 8))
    s1 = av(op_type="AddSub", sign=1, shift=0, qint=_q(True, 25, 8))
    for (p0, p1, s) in [(x0, c, s0), (x1, c, s1)]:
        g.add_edge(p0, s); g.pmap[(p0, s)] = {"port": 0}
        g.add_edge(p1, s); g.pmap[(p1, s)] = {"port": 1}
    g.pmap["arch"] = {"spec_version": 0, "inp_shifts": [0, 0],
                  "outputs": [{"vertex_id": s0, "shift": 0, "neg": False},
                              {"vertex_id": s1, "shift": 0, "neg": False}]}
    stamp(g, ARCH_IR)
    assert ARCH_IR.validate(g).ok

    h = ARCH_IR.optimize("fuse_const_add", g)
    counts = _op_counts(h)
    assert counts.get("AddConst", 0) == 2
    assert counts.get("AddSub", 0) == 0
    assert "Const" not in counts                     # both edges gone -> removed
    np.testing.assert_array_equal(_eval_many(g), _eval_many(h))


# ---------- end-to-end on the lowered JEDI graph ----------------------------

def test_end_to_end_jedi_bit_exact(jedi_nn_graph) -> None:
    g_op = LOWER_NN_TO_OP.run(jedi_nn_graph)
    g_arch = LOWER_OP_TO_ARCH.run(g_op)

    pot = ARCH_IR.analyze("const_fusion_potential", g_arch).metrics
    assert pot["fusable"] > 0                        # the lowering produces targets

    before = _op_counts(g_arch)
    h = ARCH_IR.optimize("fuse_const_add", g_arch)   # framework-gated conformance
    after = _op_counts(h)

    assert after.get("AddConst", 0) == pot["fusable"]
    assert after.get("AddSub", 0) == before["AddSub"] - pot["fusable"]
    np.testing.assert_array_equal(_eval_many(g_arch), _eval_many(h))


def test_fusion_is_idempotent(jedi_nn_graph) -> None:
    g_arch = LOWER_OP_TO_ARCH.run(LOWER_NN_TO_OP.run(jedi_nn_graph))
    h1 = ARCH_IR.optimize("fuse_const_add", g_arch)
    h2 = ARCH_IR.optimize("fuse_const_add", h1)
    assert _op_counts(h1) == _op_counts(h2)          # second pass is a no-op
    np.testing.assert_array_equal(_eval_many(h1), _eval_many(h2))
