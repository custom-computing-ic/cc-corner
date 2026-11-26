"""DA-OPTIMIZED folded JEDI network (emit_folded_network optimize=True) vs the
KERAS GOLD — model-anchored evaluation tier, ported onto preservation.harness.

    <heterograph-python> -m evaluation.fold_network_da [n] [--cmvm]

The correctness GATE for `OQ-daopt-001`: turning Alkaid's DA optimization ON for
every folded kernel (multiplierless shift-add datapaths, assembled via the
kernels' fixed-layout *_wrapper modules with pruned features zero-filled) must
not change a single output bit. Two legs, both on the SHIPPED emitter
(`fold_network.emit_folded_network(optimize=True)`):

  1. BIT-EXACT to Keras at P=8 (the idempotent-input methodology of
     fold_network_keras — H.idempotent_samples).
  2. FOLD-INVARIANCE incl. a padded factor: P=8 vs P=3 (T=3, 1 pad lane)
     bit-identical — the pad path and the DA path composed.

Area context (measured): optimize=True takes a lane kernel 80 -> 0 MULT18X18D
for ~+700 LUT-equiv; this script establishes the numerics are untouched.
Needs the heterograph env (assembly/emit) + the alkaid venv (verilator, and
keras+hgq for the gold — computed in an alkaid subprocess by H.keras_gold).

Expected on the p8x3f model: 256/256 exact vs Keras, fold_invariant_P8_eq_P3pad
true. The shared plumbing (Verilator build, the multipass C++ harness, the
subprocess+assert drive, xbits, decode, stats, keras gold) is the harness; the
model/graph load, DA emit calls, factor sweep, input construction, the out_shift
decode fork, and the result.json verdict are this check's own.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # repo root
from preservation import harness as H                             # noqa: E402

# The p8x3f trained checkpoint, resolved through H.JEDI (the file moved out of
# bench/, so never __file__). Same model fold_network_keras' gold read.
MODEL_KERAS = H.JEDI / "models" / (
    "3feat-perminv_p8_epoch=1087-acc=66.97%-val_acc=66.60%-EBOPs=170586.keras")


@H.guard_main
def main(argv):
    """argv: [n_samples] [graph_dir] [model.keras] [--cmvm] — defaults preserve
    the p8x3f behavior (result paths and schema unchanged for the default)."""
    cmvm = "--cmvm" in argv
    pos = [a for a in argv if not a.startswith("-")]
    ns = int(pos[0]) if len(pos) > 0 else 256
    graph_dir = pos[1] if len(pos) > 1 else "graph_p8x3f"
    model_keras = Path(pos[2]) if len(pos) > 2 else MODEL_KERAS

    H.require("verilator", "alkaid")
    from emit.alkaid import AlkaidEmitter
    from optimisation.network import emit_folded_network

    em = AlkaidEmitter()
    tag = "" if graph_dir == "graph_p8x3f" else f"_{Path(graph_dir).name}"
    work = H.JEDI / "out" / (("fold_network_da_cmvm" if cmvm
                              else "fold_network_da") + tag)
    shutil.rmtree(work, ignore_errors=True); work.mkdir(parents=True)

    spec, kernels = H.load_folded_graph(H.JEDI / graph_dir)
    NP, F = spec["n_particles"], spec["n_features"]
    print(f"emitting DA-optimized folded network (optimize=True, cmvm={cmvm}, "
          f"{Path(graph_dir).name}: N={NP}, F={F}) at P={NP} and padded P=3 ...",
          flush=True)
    m8 = emit_folded_network(spec, kernels, NP, em, work / f"emit_p{NP}",
                             optimize=True, cmvm=cmvm)
    m3 = emit_folded_network(spec, kernels, 3, em, work / "emit_p3",
                             optimize=True, cmvm=cmvm)

    K1, TAIL = m8["K1"], m8["TAIL"]
    N, XW = m8["N"], m8["in_lane_bits"]
    out_sl, out_q, out_sh = TAIL["out_sl"], TAIL["out_q"], TAIL["out_sh"]
    NO = m8["out_features"]
    assert NO == len(out_sl), f"outputs mismatch: {NO}/{len(out_sl)}"
    n_passes = m8["n_passes"]

    # idempotent inputs (same methodology as fold_network_keras): each
    # (particle,feature) drawn on its OWN input-quant grid, within its OWN range,
    # so the per-element input quantizer is a no-op and does not confound the
    # comparison. The first per-lane consumer of the input node (no hardcoded name).
    input_node = next(n["name"] for n in spec["nodes"] if n["op"] == "input")
    first_layer = next(n["name"] for n in spec["nodes"]
                       if input_node in n.get("inbound", []))
    xv = H.idempotent_samples(kernels, first_layer, N, F, ns, seed=7)

    # Pack each lane into its XW-wide input port (LSB-first, per-feature two's-
    # complement at each in_sl slice). The wrapper's model_inp is XW=ib bits and
    # its high bits are don't-care pads (ib may exceed max(lo+w)); pad the packed
    # vector back up to XW so exactly XW ints/lane reach the sim — bit-identical
    # to the original xbits = [0]*XW. DA may prune kif-0 input features (p16x16f
    # has 26): in_sl/in_q cover the SURVIVORS, and in_map gives each slot's
    # nominal feature index — pruned features are constant 0 (baked into the DA
    # kernel) and the idempotent draw only ever produces 0 for them anyway.
    # On p8 (no pruning) in_map is the identity, so this packing is byte-
    # identical to the previous range(F) form.
    in_map = K1.get("in_map", list(range(len(K1["in_sl"]))))
    in_fr = [H.qint_frac(q) for q in K1["in_q"]]

    def _lane(row):
        b = H.pack_lane([row[j] for j in in_map], K1["in_sl"], in_fr)
        return b + [0] * (XW - len(b))

    samples = [[_lane(xv[s, k]) for k in range(N)] for s in range(ns)]

    def _sim_lines(meta):
        """Build + run the fold-`meta['P']` DA design; return raw stdout lines."""
        sim = H.render_harness(meta["top"], family="multipass",
                               out_mode="field_slice", n_passes=n_passes)
        exe = H.verilate(work / f"p{meta['P']}", meta["verilog"], sim,
                         meta["top"], lut_stub=True)
        header = [ns, N, meta["P"], H.steps_for(N, meta["P"]), XW, NO]
        return H.run_sim(exe, H.serialize_stdin(header, samples,
                                                field_specs=out_sl)).lines

    print(f"building P={NP} + padded P=3 DA-optimized designs, {ns} samples ...",
          flush=True)
    l8 = _sim_lines(m8)
    l3 = _sim_lines(m3)

    fold_inv = (l8 == l3)

    def decode(lines):
        """Decode the sim's per-field output lines to a (ns, NO) float array."""
        out = np.zeros((ns, NO), dtype=np.float64)
        for i, ln in enumerate(lines):
            # out_shift FORK: the DA path carries a real per-field out_shift, so
            # the port's TRUE frac = qint_frac(step) - out_sh[f] (with
            # optimize=False out_sh[f] == 0). decode_fields sign-extends by the
            # PACKED slice width, exactly as the legacy decode did.
            out[i] = H.decode_fields(list(map(int, ln.split())), out_sl, out_q,
                                     out_sh=out_sh)
        return out

    ours = decode(l8)
    gold = H.keras_gold(model_keras, xv, batch=1024)

    result = {
        "n_samples": ns,
        "emitter": "fold_network.emit_folded_network(optimize=True"
                   + (", cmvm=True)" if cmvm else ")"),
        f"fold_invariant_P{NP}_eq_P3pad": bool(fold_inv),
        **H.compare(ours, gold),
    }
    print(json.dumps(result, indent=2))
    (work / "result.json").write_text(json.dumps(result, indent=2))
    for i in range(min(3, ns)):
        print(f"  sample {i}: ours={np.round(ours[i], 4).tolist()}  "
              f"gold={np.round(gold[i], 4).tolist()}")
    ok = fold_inv and result["exact_match_rate"] == 1.0
    print("DA-OPTIMIZED FOLDED NETWORK:",
          "BIT-EXACT + FOLD-INVARIANT" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
