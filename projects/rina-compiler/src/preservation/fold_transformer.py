"""Folded TRANSFORMER end-to-end, on the shared preservation harness.

    <heterograph-python> -m preservation.fold_transformer [factor2] [linformer] [da]

Emits the transformer at factor=1 (spatial) and factor2 (folded) with the
OpPlan-driven Graphite emitter, simulates both under Verilator, and checks
FOLD-INVARIANCE (f1 == f2 bit-identical) — the Phase-3 gate. There is no trained
transformer checkpoint, so the network has no numerical ground truth; the
folding TRANSFORM preserving the computation exactly (whatever it is) is the
achievable correctness criterion. The equality against the UNROLLED whole-graph
emit's reference interpreter (same Op-IR graph, different decomposition) is
reported INFORMATIONALLY only.

With `da`, emits the same at optimize=True — Alkaid's DA optimization, i.e.
multiplierless shift-add kernels — and gates on TWO model-free claims:
  1. DA FOLD-INVARIANCE: DA f1 == DA f{factor2} (folding still preserves the fn)
  2. DA-EQUIVALENCE: DA f1 == baseline(multiplier) f1, bit-identical — turning DA
     on changes ZERO output bits. This is the transformer analogue of the JEDI
     fold_network_da gate (there proven against Keras; here, with no checkpoint,
     proven against the baseline emit the non-DA check already ties out).

    fold_invariance_{variant}.json       (default)
    fold_invariance_da_{variant}.json    (da)
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # repo root
from preservation import harness as H                             # noqa: E402


@H.guard_main
def main(argv):
    """Emit the transformer at factor=1 and factor2 (baseline, or DA with `da`),
    simulate, and gate on fold-invariance (+ DA-equivalence in DA mode). Returns
    0 if the gate holds, else 1 (2 if the alkaid venv / verilator is missing)."""
    args = list(argv)
    da = "da" in args
    linformer = "linformer" in args
    nums = [a for a in args if a.lstrip("-").isdigit()]
    factor2 = int(nums[0]) if nums else 4
    ns = 32
    H.require("verilator", "alkaid")

    # graphite/alkaid imports are lazy (heterograph-only). Resolve graphite_side
    # through the harness bench anchor, not __file__ (this file moved out of bench/).
    sys.path.insert(0, str(H.TRANSFORMER))
    from graphite_side import build
    from optimisation.plan import annotate_folds
    from optimisation.regions import segment_op, split_segments_at_blocks
    from optimisation.network_op import emit_folded_opnet, TOP
    from lower.op_to_arch import LOWER_OP_TO_ARCH
    from emit.alkaid import AlkaidEmitter

    em = AlkaidEmitter()
    variant = "linformer" if linformer else "transformer"
    kdir = H.TRANSFORMER / "out" / ("graph_linformer" if linformer else "graph")
    g, _w, names = build(kdir, linformer=linformer)
    g = annotate_folds(g, factor=1)
    plan = split_segments_at_blocks(g, segment_op(g))
    work = H.TRANSFORMER / "out" / ("fold_opnet_lin" if linformer else "fold_opnet")
    if da:
        work = Path(str(work) + "_da")
    shutil.rmtree(work, ignore_errors=True); work.mkdir(parents=True)

    opt = da                                     # the mode's optimize setting

    def emit(factor, optimize, label):
        """Emit one variant; the DA path sets optimize=True on every lane kernel."""
        meta = emit_folded_opnet(g, plan, em, work / label,
                                 factor=factor, optimize=optimize)
        print(f"  {label}: factor {factor}, optimize={optimize} -> "
              f"{meta['verilog'].count(chr(10))} lines", flush=True)
        return meta

    # emit the spatial reference first; its net_inputs meta drives input construction
    ref = emit(1, opt, "ref_f1")
    ni = ref["net_inputs"][0]
    assert len(ref["net_inputs"]) == 1
    N, n_el, ew, fr_in = ni["N"], ni["n_el"], ni["pitch"], ni["frac"]
    # x is signed QA (int 8 frac 6) in the bench; draw small on-grid values
    rng = np.random.default_rng(7)
    xv = rng.integers(-16, 17, size=(ns, N * n_el)) * 2.0 ** -6

    def xbits(row, meta):
        """Pack an input row into the design's lane-major net-input bit vector.

        Whole-bus packer (not H.pack_lane): the buffer is exactly the XB the
        done-poll C++ reads per sample — meta['net_inputs'][0]['bits'] — with
        contiguous e*ew wrapper slots at the single port frac fr_in, two's
        complement. pack_lane would size to max(lo+w) and could truncate the bus."""
        bits = [0] * meta["net_inputs"][0]["bits"]
        for e, val in enumerate(row):
            raw = int(round(val * 2.0 ** fr_in)) & ((1 << ew) - 1)
            for b in range(ew):
                bits[e * ew + b] = (raw >> b) & 1
        return bits

    def run(meta, label):
        """build_sim (copy each kernel's LUT memfiles) + run + decode -> (ns, NO)."""
        sim = H.render_harness(TOP, family="donepoll")
        mfs = []
        for rid, rec in meta["regions"].items():
            for kf in rec["kern"]["files"]:
                mdir = Path(kf).parent / "memfiles"
                if mdir.exists():
                    mfs += list(mdir.glob("*.mem"))
        bdir = work / f"sim_{label}"
        exe = H.verilate(bdir, meta["verilog"], sim, TOP, memfiles=mfs)
        NO, EW = meta["out_elems"], meta["out_fmt"]["pitch"]
        header = [ns, meta["net_inputs"][0]["bits"], NO, EW]
        rows = [[xbits(xv[i], meta)] for i in range(ns)]
        res = H.run_sim(exe, H.serialize_stdin(header, rows), cwd=bdir)
        # uniform out_fmt -> per-field qints for H.decode_fields: signed via k<0,
        # frac via step=2**-frac (qint_frac == frac), sign-extend at width EW.
        out_sl = [(0, EW)] * NO
        out_q = [(-1 if meta["out_fmt"]["signed"] else 1, 0,
                  2.0 ** -meta["out_fmt"]["frac"])] * NO
        out = np.zeros((len(res.lines), NO))
        for i, ln in enumerate(res.lines):
            out[i] = H.decode_fields(list(map(int, ln.split())), out_sl, out_q)
        return out

    # PRIMARY: fold-invariance (folded === spatial P=N, bit-exact) in this mode.
    r_ref = run(ref, "ref_f1")
    r_fold = run(emit(factor2, opt, f"fold_f{factor2}"), f"fold_f{factor2}")
    inv = np.array_equal(r_ref, r_fold)
    print(f"FOLD-INVARIANCE f1 vs f{factor2}{' (DA)' if da else ''}: {inv}")

    verdict = {"variant": variant, "n_samples": ns, "factors": [1, factor2],
               "optimize": bool(opt),
               "fold_invariant": bool(inv),
               "emitter": "optimisation.network_op.emit_folded_opnet (OpPlan"
                          + (", optimize=True)" if da else ")")}

    da_equiv = None
    if da:
        # DA-EQUIVALENCE: the DA folded emit must be bit-identical to the baseline
        # (multiplier) folded emit at f1 — DA changes zero output bits. With no
        # trained transformer checkpoint this is the model-free stand-in for
        # fold_network_da's bit-exact-vs-Keras gate.
        r_nd1 = run(emit(1, False, "nd_f1"), "nd_f1")
        da_equiv = np.array_equal(r_ref, r_nd1)
        verdict["da_equivalent_vs_multiplier"] = bool(da_equiv)
        print(f"DA-EQUIVALENCE (optimize=True f1 == baseline f1): {da_equiv}")

    tag = "fold_invariance" + ("_da" if da else "")
    vpath = H.TRANSFORMER / "out" / f"{tag}_{variant}.json"
    vpath.write_text(json.dumps(verdict, indent=2) + "\n")
    print(f"verdict -> {vpath}")

    # INFORMATIONAL only (baseline mode): the monolithic unrolled emit is a
    # DIFFERENT decomposition of the same op-graph. On the untrained seeded model
    # it is not a valid oracle (cut-edge requant + quantizer overflow); reported
    # for context, never asserted.
    if not da:
        try:
            em.emit(LOWER_OP_TO_ARCH.run(g), work / "unrolled", "trunc",
                    flavors=("verilog",))
            comb = work / "unrolled" / "rtl" / "model" / "comb.json.gz"
            gold = H.comblogic_eval(comb, xv, backend="python")
            d = np.abs(r_ref - gold)
            print(f"(info) vs monolithic unrolled decomposition: "
                  f"exact={float(np.mean(np.all(r_ref==gold,1))):.3f} "
                  f"max|delta|={d.max()} — not a gate on an untrained model")
        except Exception as e:               # informational; never fails the run
            print(f"(info) monolithic-unrolled comparison skipped: {e}")

    ok = inv and (da_equiv is not False)
    print(f"FOLDED TRANSFORMER{' (DA)' if da else ''}:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
