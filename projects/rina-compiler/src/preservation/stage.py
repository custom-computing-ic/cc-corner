"""In-band verification stage — the compiler self-checks after RTL emit.

Opt-in via `emit_rtl.py --verify`. This is the PRESERVATION tier run in-band: a
model-free check that the folding transform preserved the computation, using the
same `harness` machinery the out-of-band checks use. It needs no trained
checkpoint (it runs inside emit_rtl in the heterograph env, which has no Keras).

Scope: the folded emit gets a fold-invariance smoke (emitted-P design vs a freshly
re-emitted spatial P=N reference, on a few idempotent-input samples). The design
being SHIPPED is reused verbatim (meta['verilog']); only the P=N reference is
re-emitted, with the SAME optimize/cmvm so a DA-optimized emit is checked against
a DA-optimized reference (never a baseline). The unrolled emit's structural
invariants already run inside the Op->Arch->RTL lowerings (preservation.structural,
wired into each Lowering); an in-band RTL≡ALIR-reference sim for the unrolled path
is a documented follow-up (it is combinational-only and bridges to the alkaid venv).

Verdict: mode 'gate' (default) returns False on a mismatch so emit_rtl can fail
the build; mode 'warn' only warns. A missing tool / already-spatial / neuron-fold
WIP design SKIPs (returns True) — a skip is never a failure.
"""
from __future__ import annotations

import shutil
import tempfile
from pathlib import Path


def verify_folded(meta, spec, kernels, emitter, *, optimize: bool = False,
                  cmvm: bool = False, mode: str = "gate", ns: int = 16) -> bool:
    """Fold-invariance smoke for a folded emit. Returns True if fold-invariant,
    skipped, or (mode='warn') mismatched-but-non-fatal; False only on a real
    mismatch under mode='gate'."""
    from preservation import harness as H

    if meta.get("neuron_fold"):
        print("  --verify: skipped (neuron-fold tail emit is pending)")
        return True
    N, P = meta["N"], meta["P"]
    if P >= N:
        print(f"  --verify: skipped (emitted design is spatial, P={P} >= N={N})")
        return True
    try:
        H.require("verilator", "alkaid")
    except H.EnvUnavailable as e:
        print(f"  --verify: skipped (env unavailable: {e})")
        return True

    from optimisation.network import emit_folded_network

    work = Path(tempfile.mkdtemp(prefix="graphite_verify_"))
    try:
        ref = emit_folded_network(spec, kernels, N, emitter, work / "ref_kernels",
                                  out_dir=None, optimize=optimize, cmvm=cmvm)
        K1, TAIL = meta["K1"], meta["TAIL"]
        F = spec["n_features"]
        XW = meta["in_lane_bits"]
        out_sl = TAIL["out_sl"]
        n_passes = meta.get("n_passes", ref.get("n_passes", 2))
        in_fr = [H.qint_frac(q) for q in K1["in_q"]]

        # idempotent inputs: the per-element input quantizer is a no-op, so this
        # is a pure fold-invariance probe independent of any trained gold.
        input_node = next(n["name"] for n in spec["nodes"] if n["op"] == "input")
        first_layer = next(n["name"] for n in spec["nodes"]
                           if input_node in n.get("inbound", []))
        xv = H.idempotent_samples(kernels, first_layer, N, F, ns, seed=7)
        rows = [[H.pack_lane(xv[s, l], K1["in_sl"], in_fr) for l in range(N)]
                for s in range(ns)]

        def _lines(m):
            sim = H.render_harness(m["top"], family="multipass",
                                   out_mode="field_slice", n_passes=n_passes)
            exe = H.verilate(work / f"sim_p{m['P']}", m["verilog"], sim,
                             m["top"], lut_stub=True)
            header = [ns, N, m["P"], m["T"], XW, len(out_sl)]
            return H.run_sim(exe, H.serialize_stdin(header, rows, field_specs=out_sl)).lines

        ref_lines, emit_lines = _lines(ref), _lines(meta)
        ok, mism = H.fold_invariant({N: ref_lines, P: emit_lines}, ref=N)
        if ok:
            print(f"  --verify: folded P={P} == spatial P={N} on {ns} samples "
                  f"(fold-invariant, bit-identical)")
            return True
        n_bad = mism.get(P, ns)
        print(f"  --verify: FOLD-INVARIANCE BROKEN — {n_bad}/{ns} samples differ "
              f"(P={P} vs P={N})")
        return mode != "gate"
    finally:
        shutil.rmtree(work, ignore_errors=True)


def note_unrolled(latency_cutoff: float) -> bool:
    """The unrolled emit's structural invariants already ran in the lowerings; an
    in-band RTL≡ALIR-reference sim is a documented follow-up. Always returns True
    (informational)."""
    kind = "pipelined" if latency_cutoff > 0 else "combinational"
    print(f"  --verify: structural preservation invariants ran in the Op->Arch->RTL "
          f"lowerings; RTL≡reference sim for the {kind} unrolled emit is a follow-up "
          f"(run `evaluation` rtl/correctness for the model-anchored gate)")
    return True
