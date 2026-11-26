"""Tests for the emit bridge (Stage 7): Arch-IR -> ALIR CombLogic -> real
Verilog via Alkaid's RTL backend.

Alkaid-venv-dependent tests are gated on the venv being importable (same
pattern as test_alkaid_cost.py). The spec-construction tests run anywhere.
"""
from __future__ import annotations

import numpy as np
import pytest
from heterograph import HGraph

from ir.op import OP_IR
from ir.framework import stamp
from lower.op_to_arch import LOWER_OP_TO_ARCH
from emit.alkaid import AlkaidEmitter, arch_to_alir_spec, evaluate_arch

_EMITTER = AlkaidEmitter()
needs_alkaid = pytest.mark.skipif(not _EMITTER.available(),
                                  reason="alkaid venv not available")

# NOTE: ALIR quantizes every op output to its declared qint (truncating bit
# drop). Graphite stamps the tensor-op qint on all its scalar intermediates
# and does NO bit-growth inference (that is Alkaid-frontend territory), so
# emitted kernels are exact only when the declared qints cover the growth:
# f4 x f4 products need frac_bits=8 in the accumulator.
QW = {"signed": True, "int_bits": 4, "frac_bits": 4}
QACC = {"signed": True, "int_bits": 8, "frac_bits": 8}

W = [[0.5, -1.25], [2.0, 0.75], [-0.5, 1.5]]   # [K=3, N=2], on the 2^-4 grid
B = [0.25, -0.5]


def _dense_graph() -> HGraph:
    g = HGraph()

    def add(props: dict) -> int:
        v = g.add_vx()
        g.pmap[v] = {**props, "qint": props.get("qint", QW)}
        return v

    x = add({"_type": "Const", "shape": [3], "role": "input"})
    w = add({"_type": "Const", "shape": [3, 2], "role": "weight",
             "values": [c for row in W for c in row]})
    mm = add({"_type": "MatMul", "shape": [2], "qint": QACC})
    g.add_edge(x, mm); g.add_edge(w, mm)
    b = add({"_type": "Const", "shape": [2], "role": "bias", "values": B})
    ad = add({"_type": "Add", "shape": [2], "qint": QACC})
    g.add_edge(mm, ad); g.add_edge(b, ad)
    r = add({"_type": "ReLU", "shape": [2],
             "qint": {"signed": False, "int_bits": 8, "frac_bits": 8}})
    g.add_edge(ad, r)
    out = add({"_type": "Output", "shape": [2],
               "qint": {"signed": False, "int_bits": 8, "frac_bits": 8}})
    g.add_edge(r, out)
    stamp(g, OP_IR)
    assert OP_IR.validate(g).ok
    return g


def _lut_graph() -> HGraph:
    g = HGraph()

    def add(props: dict) -> int:
        v = g.add_vx()
        g.pmap[v] = props
        return v

    qin = {"signed": False, "int_bits": 2, "frac_bits": 4}
    qout = {"signed": False, "int_bits": 1, "frac_bits": 7}
    x = add({"_type": "Const", "shape": [4], "role": "input", "qint": qin})
    e = add({"_type": "UnaryLUT", "table": "exp", "shape": [4], "qint": qout})
    g.add_edge(x, e)
    out = add({"_type": "Output", "shape": [4], "qint": qout})
    g.add_edge(e, out)
    stamp(g, OP_IR)
    assert OP_IR.validate(g).ok
    return g


# ---------- spec construction (no alkaid needed) ------------------------------

def test_spec_structure() -> None:
    g_arch = LOWER_OP_TO_ARCH.run(_dense_graph())
    spec = arch_to_alir_spec(g_arch)
    assert spec["shape"] == [3, 2]
    assert len(spec["out_idxs"]) == 2
    # causality: every operand refers to an earlier op
    for i, op in enumerate(spec["ops"]):
        for ref in (op["id0"], op["id1"]):
            if op["opcode"] not in (-1, 5) and ref != -1:
                assert ref < i
    # real constant values made it through: decode data x step (consts carry
    # per-value minimal qints, so raw data is in per-value step units)
    consts = {op["data"] * op["qint"][2]
              for op in spec["ops"] if op["opcode"] == 5}
    assert consts == {c for row in W for c in row} | set(B)


def test_spec_registers_lookup_tables() -> None:
    g_arch = LOWER_OP_TO_ARCH.run(_lut_graph())
    spec = arch_to_alir_spec(g_arch)
    assert len(spec["tables"]) == 1
    assert spec["tables"][0]["fn"] == "exp"
    assert all(op["data"] == 0 for op in spec["ops"] if op["opcode"] == 8)


# ---------- execution equivalence (alkaid venv) --------------------------------

@needs_alkaid
def test_dense_kernel_bit_exact_vs_alkaid() -> None:
    g_arch = LOWER_OP_TO_ARCH.run(_dense_graph())
    rng = np.random.default_rng(7)
    for _ in range(10):
        # on-grid inputs, well inside range
        x = rng.integers(-32, 32, size=3) / 16.0
        ref = np.maximum(np.array(x) @ np.array(W) + np.array(B), 0)
        assert np.allclose(evaluate_arch(g_arch, x), ref)
        assert np.allclose(_EMITTER.execute(g_arch, x), ref), \
            f"alkaid interpreter diverges at input {x}"


@needs_alkaid
def test_lookup_kernel_close_vs_alkaid() -> None:
    g_arch = LOWER_OP_TO_ARCH.run(_lut_graph())
    x = np.array([0.0, 0.5, 1.0, 3.9375])
    got = _EMITTER.execute(g_arch, x)
    want = np.exp(-x)
    # table + output quantization: allow a step of slack per rounding regime
    assert np.all(np.abs(got - want) <= 2 ** -7 + 1e-9), (got, want)


# ---------- Verilog emission ---------------------------------------------------

@needs_alkaid
def test_emit_real_verilog_and_hls(tmp_path) -> None:
    g_arch = LOWER_OP_TO_ARCH.run(_dense_graph())
    res = _EMITTER.emit(g_arch, tmp_path / "out", "dense_kernel",
                        flavors=("verilog", "vitis"),
                        verify_inputs=np.array([1.0, 1.0, 0.0]))
    # RTL project under out/rtl/
    assert "src/dense_kernel.v" in res["verilog_files"]
    top = (tmp_path / "out" / "rtl" / "src" / "dense_kernel.v").read_text()
    assert "module dense_kernel" in top
    # HLS C++ project under out/hls/
    assert res["hls_files"], "expected HLS C++ files"
    hls_text = "".join((tmp_path / "out" / "hls" / f).read_text()
                       for f in res["hls_files"])
    assert "model_inp" in hls_text or "dense_kernel" in hls_text
    # surrogate metrics are real (non-zero for a MAC kernel)
    assert res["luts"] > 0
    assert res["comb_delay_ns"] > 0
    # the interpreter ran alongside the emit and matches the reference
    ref = np.maximum(np.array([1.0, 1.0, 0.0]) @ np.array(W) + np.array(B), 0)
    assert np.allclose(np.array(res["outputs"]), ref)
