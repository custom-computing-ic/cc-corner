"""Pytest fixtures shared across the test suite."""
from __future__ import annotations

import pytest
from heterograph import HGraph
from ir.nn import NN_IR
from ir.framework import stamp


def _q(signed: bool, int_bits: int, frac_bits: int) -> dict:
    return {"signed": signed, "int_bits": int_bits, "frac_bits": frac_bits}


@pytest.fixture
def qint_default() -> dict:
    """A representative qint used widely in fixtures: 9-bit signed (4 int + 4 frac)."""
    return _q(True, 4, 4)


@pytest.fixture
def qint_relu() -> dict:
    """Output qint for ReLU outputs: 8-bit unsigned."""
    return _q(False, 2, 6)


@pytest.fixture
def jedi_nn_graph() -> HGraph:
    """Hand-built JEDI-shaped NN-IR:
        Input[4,2] -> Embedding(2->3) -> ReLU -> SumPool -> Dense(3->2) -> Output[2]
    """
    g = HGraph()

    def add(props: dict) -> int:
        v = g.add_vx()
        g.pmap[v] = props
        return v

    inp = add({"_type": "Input",      "shape": [4, 2],
               "qint": _q(True, 4, 4)})
    emb = add({"_type": "Embedding",  "in_features": 2, "out_features": 3,
               "has_bias": True, "qint": _q(True, 2, 6)})
    r1  = add({"_type": "ReLU",       "qint": _q(False, 2, 6)})
    sp  = add({"_type": "SumPool",    "axis": 0,
               "qint": _q(False, 4, 6)})
    d2  = add({"_type": "Dense",      "in_features": 3, "out_features": 2,
               "has_bias": True, "qint": _q(True, 3, 4)})
    out = add({"_type": "Output",     "qint": _q(True, 3, 4)})

    for s, t in [(inp, emb), (emb, r1), (r1, sp), (sp, d2), (d2, out)]:
        g.add_edge(s, t)
    return stamp(g, NN_IR)


@pytest.fixture
def jedi_interaction_nn_graph() -> HGraph:
    """JEDI-linear-shaped NN-IR WITH the interaction branch (a diamond):

        Input[4,3] -> Embedding(3->8) =emb0
          emb0 -> SumPool =aggregate branch-> Dense(8->8) =summary
          emb0 -> Embedding(8->8) =emb1 (main per-particle stream)
          Add(emb1, summary broadcast) =residual/interaction
            -> Embedding(8->8) -> SumPool -> Dense(8->4) -> Output

    Mirrors JEDI-linear's interaction block: a per-particle stream and a global
    summary that rejoin via QAdd. Exercises branch + convergence in the folder.
    """
    g = HGraph()

    def add(props: dict) -> int:
        v = g.add_vx()
        g.pmap[v] = props
        return v

    inp  = add({"_type": "Input", "shape": [4, 3], "qint": _q(True, 4, 4)})
    emb0 = add({"_type": "Embedding", "in_features": 3, "out_features": 8,
                "has_bias": True, "qint": _q(True, 2, 6)})
    poolA = add({"_type": "SumPool", "axis": 0, "qint": _q(True, 4, 6)})
    summ = add({"_type": "Dense", "in_features": 8, "out_features": 8,
                "has_bias": True, "qint": _q(True, 2, 6)})
    emb1 = add({"_type": "Embedding", "in_features": 8, "out_features": 8,
                "has_bias": True, "qint": _q(True, 2, 6)})
    resid = add({"_type": "Add", "qint": _q(True, 3, 6)})
    emb2 = add({"_type": "Embedding", "in_features": 8, "out_features": 8,
                "has_bias": True, "qint": _q(True, 2, 6)})
    poolB = add({"_type": "SumPool", "axis": 0, "qint": _q(True, 4, 6)})
    dense = add({"_type": "Dense", "in_features": 8, "out_features": 4,
                 "has_bias": True, "qint": _q(True, 3, 4)})
    out  = add({"_type": "Output", "qint": _q(True, 3, 4)})

    for s, t in [(inp, emb0),
                 (emb0, poolA), (poolA, summ),      # aggregate branch
                 (emb0, emb1),                        # per-particle stream
                 (emb1, resid), (summ, resid),        # QAdd join
                 (resid, emb2), (emb2, poolB),
                 (poolB, dense), (dense, out)]:
        g.add_edge(s, t)
    return stamp(g, NN_IR)


@pytest.fixture
def jedi_nn_with_bn(jedi_nn_graph: HGraph) -> HGraph:
    """The JEDI graph with a BatchNorm inserted between Embedding and ReLU."""
    g = jedi_nn_graph.copy()
    # find the Embedding -> ReLU edge and splice in BatchNorm
    emb = next(v for v in g.vertices
               if g.pmap[v].get("_type") == "Embedding")
    r1  = next(iter(g.out_vx(emb)))
    g.rm_edge((emb, r1))
    bn = g.add_vx()
    g.pmap[bn] = {"_type": "BatchNorm", "num_features": 3,
                          "qint": _q(True, 2, 6)}
    g.add_edge(emb, bn)
    g.add_edge(bn, r1)
    return stamp(g, NN_IR)
