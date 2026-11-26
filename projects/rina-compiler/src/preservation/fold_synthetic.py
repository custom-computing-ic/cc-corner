"""Generality proof for the folded emitter on SYNTHETIC models (preservation tier).

Two extracted models with topologies JEDI does NOT have:
  A "tri_pass"   input[6,4] -> 3 passes / 2 interactions (N=6)
  B "plain_pool" input[5,3] -> 1 pass / no interaction, odd widths (N=5)

Weights/quantizers are chosen so every intermediate is exactly representable, so
the numpy oracle is exact by construction: this verifies the emitter's STRUCTURE
(pass segmentation, interaction wiring, requants, multi-pass FSM), model-free.
Per model: numpy-oracle equality at P=N (spatial) + fold-invariance across
{N, 2, a padding factor} under Verilator.

    <heterograph-python> -m preservation.fold_synthetic [ns]
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # repo root
from preservation import harness as H                             # noqa: E402

IQ = [1, 10, 6]                     # wide identity quantizer (k,i,f)


def _iqkif(n_feat, per_particle=None):
    """Uniform (3,[P,]F) kif array wide enough to be an identity quantizer."""
    a = (np.zeros((3, per_particle, n_feat), dtype=np.int64) if per_particle
         else np.zeros((3, n_feat), dtype=np.int64))
    a[0], a[1], a[2] = IQ
    return a


def _w(rng, n_in, n_out):
    """Weights on the 0.5 grid — products/sums stay exactly on 2^-6."""
    return (rng.integers(-2, 3, size=(n_in, n_out)) * 0.5).astype(np.float32)


def _b(rng, n):
    """Biases on the 0.25 grid — exactly representable at 2^-6."""
    return (rng.integers(-2, 3, size=n) * 0.25).astype(np.float32)


def _dense(nm, inbound, n_in, n_out, N=None, relu=True):
    """A dense/embedding node dict (embedding when N is given)."""
    shape = [N, n_out] if N else [n_out]
    return {"name": nm, "class": "synthetic", "inbound": [inbound],
            "out_shape": shape, "iq_kif": list(IQ), "in": n_in, "out": n_out,
            "relu": relu, "op": "embedding" if N else "dense"}


def build_tri_pass(rng):
    """3-pass / 2-interaction synthetic model (N=6, F=4)."""
    N, F = 6, 4
    spec = {"model": "synthetic-tri-pass", "n_particles": N, "n_features": F,
            "nodes": [
        {"name": "inp", "class": "InputLayer", "inbound": [], "out_shape": [N, F], "op": "input"},
        _dense("e1", "inp", F, 8, N=N),
        {"name": "pool_a", "class": "QSum", "inbound": ["e1"], "out_shape": [1, 8],
         "iq_kif": list(IQ), "op": "sumpool", "scale": 1.0},
        _dense("g_a", "pool_a", 8, 8),
        {"name": "add1", "class": "QAdd", "inbound": ["e1", "g_a"],
         "out_shape": [N, 8], "iq_kif": list(IQ), "op": "add"},
        _dense("e2", "add1", 8, 8, N=N),
        {"name": "pool_b", "class": "QSum", "inbound": ["e2"], "out_shape": [1, 8],
         "iq_kif": list(IQ), "op": "sumpool", "scale": 1.0},
        _dense("g_b", "pool_b", 8, 8),
        {"name": "add2", "class": "QAdd", "inbound": ["e2", "g_b"],
         "out_shape": [N, 8], "iq_kif": list(IQ), "op": "add"},
        _dense("e3", "add2", 8, 8, N=N),
        {"name": "pool_c", "class": "QSum", "inbound": ["e3"], "out_shape": [8],
         "iq_kif": list(IQ), "op": "sumpool", "scale": 1.0},
        _dense("g_out", "pool_c", 8, 3, relu=False),
    ]}
    k = {}
    for nm, n_in, n_out in [("e1", F, 8), ("g_a", 8, 8), ("e2", 8, 8),
                            ("g_b", 8, 8), ("e3", 8, 8), ("g_out", 8, 3)]:
        k[nm] = _w(rng, n_in, n_out); k[nm + "__bias"] = _b(rng, n_out)
    k["e1__iqkif0"] = _iqkif(F, N)
    k["pool_a__iqkif0"] = _iqkif(8, N)
    k["g_a__iqkif0"] = _iqkif(8, 1)
    k["add1__iqkif0"] = _iqkif(8, N); k["add1__iqkif1"] = _iqkif(8, 1)
    k["e2__iqkif0"] = _iqkif(8, N)
    k["pool_b__iqkif0"] = _iqkif(8, N)
    k["g_b__iqkif0"] = _iqkif(8, 1)
    k["add2__iqkif0"] = _iqkif(8, N); k["add2__iqkif1"] = _iqkif(8, 1)
    k["e3__iqkif0"] = _iqkif(8, N)
    k["pool_c__iqkif0"] = _iqkif(8, N)
    k["g_out__iqkif0"] = _iqkif(8)

    def oracle(x):
        """Exact numpy reference for the tri_pass model on input x (N,F)."""
        r = lambda a: np.maximum(a, 0.0)
        e1 = r(x @ k["e1"] + k["e1__bias"])
        g_a = r(e1.sum(axis=0) @ k["g_a"] + k["g_a__bias"])
        e2 = r((e1 + g_a) @ k["e2"] + k["e2__bias"])
        g_b = r(e2.sum(axis=0) @ k["g_b"] + k["g_b__bias"])
        e3 = r((e2 + g_b) @ k["e3"] + k["e3__bias"])
        return e3.sum(axis=0) @ k["g_out"] + k["g_out__bias"]

    return spec, k, oracle, {"passes": 3, "N": N, "F": F, "pad_factor": 4}


def build_plain_pool(rng):
    """1-pass / no-interaction synthetic model (N=5, F=3, odd widths)."""
    N, F = 5, 3
    spec = {"model": "synthetic-plain-pool", "n_particles": N, "n_features": F,
            "nodes": [
        {"name": "inp", "class": "InputLayer", "inbound": [], "out_shape": [N, F], "op": "input"},
        _dense("e1", "inp", F, 7, N=N),
        {"name": "pool", "class": "QSum", "inbound": ["e1"], "out_shape": [7],
         "iq_kif": list(IQ), "op": "sumpool", "scale": 1.0},
        _dense("d1", "pool", 7, 6),
        _dense("d2", "d1", 6, 2, relu=False),
    ]}
    k = {}
    for nm, n_in, n_out in [("e1", F, 7), ("d1", 7, 6), ("d2", 6, 2)]:
        k[nm] = _w(rng, n_in, n_out); k[nm + "__bias"] = _b(rng, n_out)
    k["e1__iqkif0"] = _iqkif(F, N)
    k["pool__iqkif0"] = _iqkif(7, N)
    k["d1__iqkif0"] = _iqkif(7)
    k["d2__iqkif0"] = _iqkif(6)

    def oracle(x):
        """Exact numpy reference for the plain_pool model on input x."""
        r = lambda a: np.maximum(a, 0.0)
        e1 = r(x @ k["e1"] + k["e1__bias"])
        d1 = r(e1.sum(axis=0) @ k["d1"] + k["d1__bias"])
        return d1 @ k["d2"] + k["d2__bias"]

    return spec, k, oracle, {"passes": 1, "N": N, "F": F, "pad_factor": 2}


def _run(exe, meta, xs):
    """Serialize `xs`, run the sim, decode -> (len(xs), NO) float outputs."""
    K1, OUT = meta["K1"], meta["TAIL"]
    N, XW, NO = meta["N"], meta["in_lane_bits"], len(OUT["out_sl"])
    in_fr = [H.qint_frac(q) for q in K1["in_q"]]
    header = [len(xs), N, meta["P"], meta["T"], XW, NO]
    rows = [[H.pack_lane(x[l], K1["in_sl"], in_fr) for l in range(N)] for x in xs]
    res = H.run_sim(exe, H.serialize_stdin(header, rows, field_specs=OUT["out_sl"]))
    out = np.zeros((len(xs), NO))
    for i, ln in enumerate(res.lines):
        out[i] = H.decode_fields(list(map(int, ln.split())), OUT["out_sl"], OUT["out_q"])
    return out


@H.guard_main
def main(argv):
    ns = int(argv[0]) if argv else 32
    H.require("verilator", "alkaid")
    from emit.alkaid import AlkaidEmitter
    from optimisation.network import emit_folded_network
    em = AlkaidEmitter()
    work = H.JEDI / "out" / "fold_synthetic"
    shutil.rmtree(work, ignore_errors=True); work.mkdir(parents=True)
    rng = np.random.default_rng(11)
    ok = True

    for label, builder in [("tri_pass", build_tri_pass), ("plain_pool", build_plain_pool)]:
        spec, kern, oracle, info = builder(rng)
        N, F = info["N"], info["F"]
        factors = sorted({N, 2, info["pad_factor"]}, reverse=True)
        metas = {P: emit_folded_network(spec, kern, P, em, work / f"{label}_p{P}", out_dir=None)
                 for P in factors}
        n_passes = metas[factors[0]]["n_passes"]
        assert n_passes == info["passes"], \
            f"{label}: expected {info['passes']} passes, segmented {n_passes}"

        xs = [rng.integers(-2, 3, size=(N, F)).astype(np.float64) for _ in range(ns)]
        results = {}
        for P in factors:
            meta = metas[P]
            sim = H.render_harness(meta["top"], family="multipass",
                                   out_mode="field_slice", n_passes=n_passes)
            exe = H.verilate(work / f"{label}_p{P}" / "sim", meta["verilog"], sim,
                             meta["top"], lut_stub=True)
            results[P] = _run(exe, meta, xs)

        gold = np.stack([oracle(x) for x in xs])
        err = float(np.abs(results[N] - gold).max())
        inv = all(np.array_equal(results[N], results[P]) for P in factors)
        print(f"{label}: passes={n_passes} N={N} factors={factors} | "
              f"numpy-oracle max|err|={err} | fold-invariant={inv}")
        ok &= (err == 0.0) and inv

    print("SYNTHETIC GENERALITY:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
