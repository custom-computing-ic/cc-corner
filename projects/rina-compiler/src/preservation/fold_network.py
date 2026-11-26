"""WHOLE folded JEDI network, end-to-end, verified fold-invariant (preservation tier).

The assembly lives in optimisation.network.emit_folded_network (the SAME emitter
`emit_rtl.py --fold` uses). This check emits it at several fold factors —
P=8 (spatial), P=2 (folded), and a PADDED P=3 (T=3, pad 1) that does not divide
N=8 — simulates them under Verilator on identical inputs, and asserts a
bit-identical FNV digest of the whole-net out[5] against the P=8 reference — so
the design the CLI produces is the design verified, including at a fold factor
that exercises the pad-lane mask (the divisor factors {8,4,2,1} leave
pad_lanes = 0).

Since each stage is independently fold-invariant (formal + at scale) and the glue
(dense2, tail, requant, broadcast-add) is fold-independent, the whole network
folds correctly; this demonstrates it end-to-end on the real model. This is a
fold-invariance check across fold factors ONLY (no Keras tie here); the reference
digest is guarded for non-degeneracy so a stuck/constant out[5] cannot pass
vacuously.

    <heterograph-python> -m preservation.fold_network [n [P ...]]
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # repo root
from preservation import harness as H                             # noqa: E402


@H.guard_main
def main(argv):
    """Emit the folded JEDI network at several fold factors (incl. a padded one),
    simulate all on `ns` identical inputs, and assert their out[5] FNV digest is
    bit-identical to the spatial (P=N) reference. Returns 0 if fold-invariant,
    else 1 (2 if the alkaid venv / verilator is missing)."""
    ns = int(argv[0]) if argv else 256
    H.require("verilator", "alkaid")
    from emit.alkaid import AlkaidEmitter
    from optimisation.network import emit_folded_network

    work = H.JEDI / "out" / "fold_network"
    shutil.rmtree(work, ignore_errors=True); work.mkdir(parents=True)
    spec, kernels = H.load_folded_graph(H.JEDI / "graph_p8x3f")
    em = AlkaidEmitter()

    # emit designs at several fold factors via the shared emitter (same one
    # emit_rtl --fold uses); include a PADDED factor (default P=3 -> T=3, pad 1)
    # so the folded reduce's pad-lane mask (step*P+gi >= N -> 0) is exercised
    # end-to-end, not only the divisor factors {8,4,2,1} that leave pad_lanes = 0.
    factors = [int(x) for x in argv[1:]] if len(argv) > 1 else [8, 2, 3]
    factors = sorted(set(f for f in factors if 1 <= f <= 8))
    ref = max(factors)
    metas = {P: emit_folded_network(spec, kernels, P, em, work / f"emit_p{P}")
             for P in factors}
    m8 = metas[ref]
    N, XW = m8["N"], m8["in_lane_bits"]
    K1, OW, NO = m8["K1"], m8["out_bits"], m8["out_features"]
    # The FNV harness tiles OW into NO fields of OW/NO bits (integer division, as
    # the original did). When OW is not divisible by NO the top OW%NO bits are not
    # digested — but IDENTICALLY on the spatial and folded sides, so this is a
    # fold-invariance check either way (the dropped bits cannot mask a divergence
    # that fold-invariance would otherwise see, since both designs emit the same
    # y_out). Whole-network bit-exactness vs Keras is the separate evaluation-tier
    # gate (fold_network_keras), which digests every output bit via field slices.
    in_fr = [H.qint_frac(K1["in_q"][f]) for f in range(3)]

    rng = np.random.default_rng(7)
    samples = [[H.pack_lane([rng.integers(-32, 32) * 2.0 ** -in_fr[f] for f in range(3)],
                            K1["in_sl"], in_fr)
                for _ in range(N)] for _ in range(ns)]

    print(f"building whole folded network at fold factors {factors} "
          f"(ref P={ref} spatial), {ns} samples ...", flush=True)
    digests = {}
    for P in factors:
        sim = H.render_harness(metas[P]["top"], family="multipass",
                               out_mode="fnv_uniform", n_passes=2)
        exe = H.verilate(work / f"sim_p{P}", metas[P]["verilog"], sim, metas[P]["top"])
        header = [ns, N, P, H.steps_for(N, P), XW, OW, NO]
        res = H.run_sim(exe, H.serialize_stdin(header, samples))
        digests[P] = res.stdout.split()

    # non-degeneracy: a stuck/constant out[5] would pass fold-invariance vacuously.
    H.assert_varied(digests[ref])
    ok, mism = H.fold_invariant(digests, ref)
    for P in factors:
        if P == ref:
            continue
        pad = P * H.steps_for(N, P) - N
        print(f"WHOLE-NETWORK fold-invariance (out[5], P={ref} vs P={P}"
              f"{' [PADDED]' if pad else ''}): {ns - mism[P]}/{ns} bit-identical")
    print("FOLDED JEDI NETWORK FOLD-INVARIANT (incl. padded):", ok)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
