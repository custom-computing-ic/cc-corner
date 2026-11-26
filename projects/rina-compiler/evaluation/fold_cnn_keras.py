"""
Folded CNN vs Keras: bit-exactness on a TRAINED HGQ2 model + fold-invariance.

The Keras-anchored gate for the CNN path, and the first one of its class for
the general (Op-IR-native) emitter `emit_folded_opnet` — the transformer
checks can only gate fold-invariance (no trained checkpoint), and the JEDI
opnet oracle lived in a since-deleted debug script. Here a real trained
model with learned PER-ELEMENT edge quantizers is the ground truth.

Chain under test: learned-profile import (Conv2D/MaxPool2D/Flatten) -> Op-IR
with per-element edge Quantizes -> fold annotation -> region plan -> carved
per-lane Alkaid kernels + Graphite fold FSMs, with every window (conv im2col,
pool, flatten) emitted as a permuted wire bus -> Verilator.

Inputs are drawn so each pixel sits on its OWN learned input-quant grid, so
the input quantizer is idempotent and cannot manufacture a Keras gap that is
really a test artifact (the p16 lesson).

Usage: python -m evaluation.fold_cnn_keras [ns] [factors,csv] [bench] [da] [pipe[=N]]
       bench = a directory under bench/ holding graph/ + models/*.keras
               (cnn_digits: conv+maxpool+flatten; cnn_ops: same-padding +
                LeakyReLU + avgpool)
       pipe  = pipeline every folded region's per-lane kernel (Alkaid
               latency-cutoff N ns, default 5): issue 1 step/cycle, retire L
               cycles later (T+L schedule). Same gates — bit-exact vs Keras
               AND fold-invariance — now on the pipelined assembly.
Env: heterograph (drives the ~/.venvs/alkaid bridge); needs verilator.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import preservation.harness as H
from emit.alkaid import AlkaidEmitter
from ir.graph_import import (build_nn_ir_from_graph, insert_edge_quantizers,
                             load_graph, stamp_values_on_op_consts)
from lower.nn_to_op import LOWER_NN_TO_OP
from optimisation.network_op import TOP, emit_folded_opnet
from optimisation.plan import annotate_folds
from optimisation.regions import segment_op, split_segments_at_blocks

DEFAULT_BENCH = "cnn_digits"


def idempotent_image_samples(kernels: dict, first_layer: str, shape: list[int],
                             ns: int, *, seed: int) -> np.ndarray:
    """(ns, prod(shape)) images drawn so each PIXEL sits on its own learned
    input-quant grid within its own range — the image-space analogue of
    H.idempotent_samples (which assumes a rectangular (N, F) particle grid).
    Unsigned pixels draw non-negative; a pixel representing only {0} draws 0.
    """
    iqk = np.asarray(kernels[f"{first_layer}__iqkif0"])   # (3, *shape)
    kb, ib, fb = (iqk[0].reshape(-1), iqk[1].reshape(-1), iqk[2].reshape(-1))
    n = int(np.prod(shape))
    assert kb.size == n, f"iqkif has {kb.size} elements, image has {n}"
    rng = np.random.default_rng(seed)
    xv = np.zeros((ns, n), dtype=np.float64)
    for e in range(n):
        kk, it, fr = int(kb[e]), int(ib[e]), int(fb[e])
        hi = min(1 << max(it + fr, 0), 1 << max(fr + 3, 0))
        lo = (-hi + 1) if kk else 0
        if hi <= lo:            # represents only {0}
            continue
        xv[:, e] = rng.integers(lo, hi, size=ns) * 2.0 ** (-fr)
    return xv


def main(argv: list[str]) -> int:
    da = "da" in argv
    rest = [a for a in argv if a != "da"]
    cutoff = -1.0
    for a in list(rest):
        if a == "pipe" or a.startswith("pipe="):
            cutoff = float(a.split("=")[1]) if "=" in a else 5.0
            rest.remove(a)
    nums = [a for a in rest if a[0].isdigit()]
    names = [a for a in rest if not a[0].isdigit()]
    ns = int(nums[0]) if nums else 256
    factors = [int(x) for x in nums[1].split(",")] if len(nums) > 1 else [4]
    bench_name = names[0] if names else DEFAULT_BENCH
    BENCH = H.BENCH / bench_name
    GRAPH_DIR = BENCH / "graph"
    cands = sorted((BENCH / "models").glob("*.keras"))
    if not cands:
        print(f"SKIP: no checkpoint under {BENCH / 'models'}")
        return 2
    MODEL_KERAS = cands[0]

    em = AlkaidEmitter()
    if not em.available():
        print("SKIP: alkaid venv not available")
        return 2
    if shutil.which("verilator") is None:
        print("SKIP: verilator not on PATH")
        return 2
    if not (GRAPH_DIR / "graph.json").exists() or not MODEL_KERAS.exists():
        print(f"SKIP: extract the CNN graph first ({GRAPH_DIR}) — see "
              f"{BENCH / 'README.md'}")
        return 2

    spec, kernels = load_graph(GRAPH_DIR)
    g_nn, name_of = build_nn_ir_from_graph(spec, kernels,
                                           qint_profile="learned")
    g = LOWER_NN_TO_OP.run(g_nn)
    n_q = insert_edge_quantizers(g, name_of, spec, kernels)
    n_c = stamp_values_on_op_consts(g, name_of, kernels)
    print(f"import: {len(g_nn.vertices)} NN vertices -> {len(g.vertices)} Op "
          f"vertices, {n_q} edge quantizers, {n_c} consts stamped", flush=True)

    annotate_folds(g, factor=1)
    plan = split_segments_at_blocks(g, segment_op(g))
    print("plan: " + ", ".join(f"{s.id}:N={s.N}/{s.kind}" for s in plan.segments)
          + " | blocks " + ", ".join(b.id for b in plan.blocks), flush=True)

    work = BENCH / "out" / (("fold_cnn_da" if da else "fold_cnn_keras")
                            + ("_pipe" if cutoff > 0 else ""))
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)

    def emit(factor, label):
        meta = emit_folded_opnet(g, plan, em, work / label, factor=factor,
                                 optimize=da, cmvm=da, latency_cutoff=cutoff)
        lat = {rid: rec["kern"]["latency"]
               for rid, rec in meta["regions"].items() if rec["kern"]["latency"]}
        print(f"  {label}: factor {factor}, optimize={da} -> "
              f"{meta['verilog'].count(chr(10))} lines"
              + (f", kernel latencies {lat}" if lat else ""), flush=True)
        return meta

    ref = emit(1, "ref_f1")
    assert len(ref["net_inputs"]) == 1, ref["net_inputs"]
    ni = ref["net_inputs"][0]
    img_shape = spec["input_shape"]
    n_in, ew, fr_in = ni["n_el"], ni["pitch"], ni["frac"]
    assert n_in == int(np.prod(img_shape)), (
        f"net input carries {n_in} elements, expected the flat image "
        f"{int(np.prod(img_shape))} — the window gather must permute in RTL")

    first = next(nd["name"] for nd in spec["nodes"] if nd["op"] == "conv")
    xv = idempotent_image_samples(kernels, first, img_shape, ns, seed=7)

    def xbits(row):
        """Pack one flat image into the design's net-input bit vector (the
        row-major H,W,C order Alkaid's tracer ravels to)."""
        bits = [0] * ni["bits"]
        for e, val in enumerate(row):
            raw = int(round(val * 2.0 ** fr_in)) & ((1 << ew) - 1)
            for b in range(ew):
                bits[e * ew + b] = (raw >> b) & 1
        return bits

    def run(meta, label):
        sim = H.render_harness(TOP, family="donepoll")
        mfs = []
        for _rid, rec in meta["regions"].items():
            for kf in rec["kern"]["files"]:
                mdir = Path(kf).parent / "memfiles"
                if mdir.exists():
                    mfs += list(mdir.glob("*.mem"))
        bdir = work / f"sim_{label}"
        exe = H.verilate(bdir, meta["verilog"], sim, TOP, memfiles=mfs)
        NO, EW = meta["out_elems"], meta["out_fmt"]["pitch"]
        header = [ns, ni["bits"], NO, EW]
        rows = [[xbits(xv[i])] for i in range(ns)]
        res = H.run_sim(exe, H.serialize_stdin(header, rows), cwd=bdir)
        out_sl = [(0, EW)] * NO
        # per-element signedness when the emitter provides it (DA can prove
        # individual outputs unsigned and pack them at full slot width)
        sel = meta["out_fmt"].get("sel") or [meta["out_fmt"]["signed"]] * NO
        out_q = [(-1 if sel[e % len(sel)] else 1, 0,
                  2.0 ** -meta["out_fmt"]["frac"]) for e in range(NO)]
        out = np.zeros((len(res.lines), NO))
        for i, ln in enumerate(res.lines):
            out[i] = H.decode_fields(list(map(int, ln.split())), out_sl, out_q)
        return out

    gold = H.keras_gold(MODEL_KERAS,
                        xv.reshape(ns, *img_shape).astype(np.float32))
    # non-degeneracy: a constant gold would make every gate hold vacuously
    H.assert_varied([tuple(r) for r in gold])

    r_ref = run(ref, "ref_f1")
    m_ref = H.compare(r_ref, gold)
    print(f"ORACLE spatial f1: {m_ref['exact_match_rate'] * ns:.0f}/{ns} exact, "
          f"max|err| {m_ref['max_abs_err']}, "
          f"argmax {m_ref['argmax_agreement']}", flush=True)

    per_factor: dict[str, dict] = {}
    ok = m_ref["exact_match_rate"] == 1.0
    for f2 in factors:
        r_f = run(emit(f2, f"fold_f{f2}"), f"fold_f{f2}")
        m = H.compare(r_f, gold)
        inv = bool(np.array_equal(r_ref, r_f))
        print(f"ORACLE folded f{f2}: {m['exact_match_rate'] * ns:.0f}/{ns} "
              f"exact, max|err| {m['max_abs_err']};  "
              f"FOLD-INVARIANT f1=={f2}: {inv}", flush=True)
        per_factor[str(f2)] = {**m, "fold_invariant": inv}
        ok = ok and inv and m["exact_match_rate"] == 1.0

    verdict = {"check": "fold_cnn_keras" + ("_da" if da else "")
               + ("_pipe" if cutoff > 0 else ""),
               "bench": bench_name, "model": str(MODEL_KERAS.name),
               "n_samples": ns, "optimize": bool(da), "factors": factors,
               "latency_cutoff": cutoff,
               "spatial": m_ref, "per_factor": per_factor,
               "gates": "bit-exact vs Keras AND fold-invariance",
               "emitter": "optimisation.network_op.emit_folded_opnet (OpPlan)"}
    (work / "result.json").write_text(json.dumps(verdict, indent=2))
    print(("PASS" if ok else "FAIL") + f" — {work / 'result.json'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(H.guard_main(main)())
