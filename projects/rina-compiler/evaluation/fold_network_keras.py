"""WHOLE folded JEDI network (the SHIPPED emitter) vs the KERAS GOLD.

    <heterograph-python> -m evaluation.fold_network_keras [n] [graph_dir] [model.keras]

Drives `fold_network.emit_folded_network` — the SAME emitter `emit_rtl.py --fold`
uses — so this proves the shipped folded design is bit-exact to Keras (no copied
assembly to drift). It decodes the P=8 network's `out[5]` and compares to the
Keras gold on inputs drawn so the per-particle input quantizer is idempotent (a
no-op, removed as a confound), and also self-checks fold-invariance (P=8 vs P=2).

History: with uniform-grid boundary glue this was NOT bit-exact (~59% argmax);
after carrying the real per-feature edge quantizers through all six inter-kernel
edges (fold_network.py + fold_lane.py) it is exact (256/256, max|err| 0.0).

Needs the heterograph env for assembly + the alkaid venv (verilator, and
keras+hgq for the gold; the gold is computed in an alkaid subprocess).

Ported onto preservation.harness: the C++ sim harness, the verilate/build,
the sim subprocess, xbits/decode, the Keras-gold bridge, the fold-invariance
digest compare, the metric plumbing and the _frac/_sgn helpers are now shared
harness calls. The model/graph/checkpoint are resolved through H.JEDI (the file
moved out of bench/, so __file__ can no longer anchor the data). All
check-specific logic — the emit calls, K1/TAIL carving, idempotent-input
construction, the header field order and the two-pass drive — is unchanged.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # repo root
from preservation import harness as H                             # noqa: E402

# the shipped p8x3f Keras checkpoint (resolved through H.JEDI, not __file__).
MODEL_KERAS = H.JEDI / "models" / (
    "3feat-perminv_p8_epoch=1087-acc=66.97%-val_acc=66.60%-EBOPs=170586.keras")


@H.guard_main
def main(argv):
    """Emit the shipped folded network (P=N and P=2), decode its out[5] on `ns`
    idempotent-input samples, and compare against the Keras gold (also self-
    checking P=N vs P=2 fold-invariance); write result.json.

        argv: [n_samples] [graph_dir] [model.keras] [pipe[=N]]

    `pipe` pipelines every per-lane kernel (Alkaid latency-cutoff N ns,
    default 5) — same gates (Keras bit-exactness + fold-invariance) on the
    latency-aware T+L folded schedule.

    Returns 0 on success, 2 (via H.require) if the alkaid venv / verilator is
    missing.
    """
    cutoff = -1.0
    argv = list(argv)
    for a in list(argv):
        if a == "pipe" or a.startswith("pipe="):
            cutoff = float(a.split("=")[1]) if "=" in a else 5.0
            argv.remove(a)
    ns = int(argv[0]) if len(argv) > 0 else 256
    graph_dir = argv[1] if len(argv) > 1 else "graph_p8x3f"
    model_path = argv[2] if len(argv) > 2 else None

    H.require("verilator", "alkaid")

    from emit.alkaid import AlkaidEmitter
    from optimisation.network import emit_folded_network

    em = AlkaidEmitter()
    model_keras = Path(model_path) if model_path is not None else MODEL_KERAS
    work = H.JEDI / "out" / (f"fold_network_keras_{Path(graph_dir).name}"
                             + ("_pipe" if cutoff > 0 else ""))
    shutil.rmtree(work, ignore_errors=True); work.mkdir(parents=True)

    spec, kernels = H.load_folded_graph(H.JEDI / graph_dir)
    NP = spec["n_particles"]; F = spec["n_features"]
    print(f"emitting shipped folded network ({Path(graph_dir).name}: N={NP}, F={F}) "
          f"at P={NP}, P=2"
          + (f", pipelined (cutoff {cutoff:g})" if cutoff > 0 else "")
          + " ...", flush=True)
    m8 = emit_folded_network(spec, kernels, NP, em, work / "emit_spatial",
                             latency_cutoff=cutoff)
    m2 = emit_folded_network(spec, kernels, 2, em, work / "emit_folded",
                             latency_cutoff=cutoff)
    if cutoff > 0:
        print(f"  pass lane latencies: P={NP}: {m8['pass_latency']}  "
              f"P=2: {m2['pass_latency']}", flush=True)

    K1, TAIL = m8["K1"], m8["TAIL"]
    N, XW = m8["N"], m8["in_lane_bits"]
    out_sl, out_q = TAIL["out_sl"], TAIL["out_q"]
    NO = m8["out_features"]
    assert NO == len(out_sl), f"outputs mismatch: {NO}/{len(out_sl)}"
    n_passes = m8["n_passes"]

    # idempotent inputs: each (particle,feature) on its OWN input-quant grid,
    # within its OWN range -> the per-particle/per-feature input quantizer is a
    # no-op, so it does not confound the comparison. The input layer is the
    # spec's first per-lane consumer of the input node (no hardcoded name).
    input_node = next(n["name"] for n in spec["nodes"] if n["op"] == "input")
    first_layer = next(n["name"] for n in spec["nodes"]
                       if input_node in n.get("inbound", []))
    xv = H.idempotent_samples(kernels, first_layer, N, F, ns, seed=7)

    # pack each per-particle feature row into the network's input bit vector.
    in_fr = [H.qint_frac(K1["in_q"][f]) for f in range(F)]
    samples = [[H.pack_lane(xv[s, k], K1["in_sl"], in_fr) for k in range(N)]
               for s in range(ns)]

    def run_fold(meta):
        """Verilate the fold-P design and stream the sample batch through it,
        returning the raw per-sample output lines."""
        P = meta["P"]; T = H.steps_for(N, P)
        sim = H.render_harness(meta["top"], family="multipass",
                               out_mode="field_slice", n_passes=n_passes)
        exe = H.verilate(work / f"p{P}", meta["verilog"], sim, meta["top"],
                         lut_stub=True)
        stdin = H.serialize_stdin([ns, N, P, T, XW, NO], samples,
                                  field_specs=out_sl)
        return H.run_sim(exe, stdin).lines

    print(f"building shipped folded network P=8 + P=2, {ns} idempotent-input samples ...",
          flush=True)
    l8 = run_fold(m8)
    l2 = run_fold(m2)

    fold_inv, _ = H.fold_invariant({m8["P"]: l8, m2["P"]: l2}, ref=m8["P"])

    ours = np.zeros((ns, NO), dtype=np.float64)
    for i, ln in enumerate(l8):
        ours[i] = H.decode_fields(list(map(int, ln.split())), out_sl, out_q)
    gold = H.keras_gold(model_keras, xv, mode="subprocess", batch=1024)

    metrics = H.compare(ours, gold)
    result = {
        "n_samples": ns,
        "emitter": "fold_network.emit_folded_network (shipped, via emit_rtl --fold)",
        f"fold_invariant_P{NP}_eq_P2": bool(fold_inv),
        "exact_match_rate": metrics["exact_match_rate"],
        "max_abs_err": metrics["max_abs_err"],
        "mean_abs_err": metrics["mean_abs_err"],
        "argmax_agreement": metrics["argmax_agreement"],
    }
    print(json.dumps(result, indent=2))
    (work / "result.json").write_text(json.dumps(result, indent=2))
    for i in range(min(3, ns)):
        print(f"  sample {i}: ours={np.round(ours[i],4).tolist()}  "
              f"gold={np.round(gold[i],4).tolist()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
