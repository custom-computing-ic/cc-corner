"""SCALED fold-invariance of the REAL-kernel interaction block: pool1 bit-identical
across a sweep of fold factors (default {8,4,2,3,5}) over N samples (default 4096,
matching verify_rtl.py's sample count). The sweep includes PADDED fold factors —
P=3 (T=3, pad 1) and P=5 (T=2, pad 2), which do NOT divide N=8 — so the folded
reduce's pad-lane mask (step*P+gi >= N -> 0) is exercised on the real kernels, not
just the divisor-only factors {8,4,2,1} that leave pad_lanes = 0.

    <heterograph-python> -m preservation.fold_scale [n_samples [P ...]]

Interaction lane (real trained kernels, optimize=False for feature-aligned I/O):
    x -> K2(emb0+emb1) -> bcast_add(global) -> K3(emb3)
folded over the 8 particles into pool1. Each sample's pool1 is digested (FNV-1a
over the 64 fields) and the digests compared across fold factors. Bit-identical
across P == folding is function-preserving at scale — this establishes
fold-invariance ONLY (folded == spatial), not folded == Keras. That the folded
whole-network output equals Keras is a SEPARATE claim, established directly by
verify_fold_network_keras.py (256/256, max|err| 0.0, via per-feature edge quants);
do not infer it compositionally from this fold-invariance check. Needs the alkaid
venv + verilator.
"""
from __future__ import annotations

import math
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # repo root
from preservation import harness as H                             # noqa: E402


@H.guard_main
def main(argv):
    """Fold the real-kernel interaction block over N=8 particles at a sweep of
    fold factors (incl. padded), simulate `ns` samples, and assert every
    pool1 digest is bit-identical to the spatial (P=N) reference. Returns 0 if
    fold-invariant, else 1 (2 if the alkaid venv / verilator is missing)."""
    ns = int(argv[0]) if argv else 4096
    H.require("verilator", "alkaid")

    from ir.graph_import import load_graph, fold_pool_scales
    from lower.op_to_arch import LOWER_OP_TO_ARCH
    from emit.alkaid import AlkaidEmitter
    from optimisation.lane import build_lane_kernel, build_chain_kernel, io_slices, parse_model_ports
    from optimisation.bind import ControlFSM, LaneAssignment, _lane_slots, _sel_bits
    from optimisation.emit import AddField, FieldSpec, emit_bcast_add, emit_folded_reduce

    em = AlkaidEmitter()
    work = H.JEDI / "out" / "fold_scale"; shutil.rmtree(work, ignore_errors=True); work.mkdir(parents=True)
    s0, k0 = load_graph(str(H.JEDI / "graph_p8x3f")); spec, kernels = fold_pool_scales(s0, k0)

    def emit(g, name):
        """Lower + emit `g` as Verilog and return its file list + port slices/qints."""
        ga = LOWER_OP_TO_ARCH.run(g); res = em.emit(ga, work / name, name, flavors=("verilog",), optimize=False)
        src = work / name / "rtl" / "src"; text = (src / f"{name}.v").read_text(); ib, ob = parse_model_ports(text)
        return {"files": sorted(src.glob("*.v")) + sorted((src / "static").glob("*.v")), "ib": ib, "ob": ob,
                "in_sl": io_slices(text, "model_inp"), "out_sl": io_slices(text, "model_out"),
                "in_q": res["in_qints"], "out_q": res["out_qints"]}

    K2 = emit(build_chain_kernel(spec, kernels, ["q_einsum_dense_batchnorm", "q_einsum_dense_batchnorm_1"],
                                 ["q_einsum_dense_batchnorm_1"])[0], "k2")
    K3 = emit(build_lane_kernel(spec, kernels, "q_einsum_dense_batchnorm_3")[0], "k3")
    G = emit(build_lane_kernel(spec, kernels, "q_einsum_dense_batchnorm_2")[0], "gd2")
    NF, N, XW = 64, 8, K2["ib"]
    fields, ao, bo, zo = [], 0, 0, 0
    for f in range(NF):
        fields.append(AddField(ao, K2["out_sl"][f][1], H.qint_frac(K2["out_q"][f]), H.qint_signed(K2["out_q"][f]),
                               bo, G["out_sl"][f][1], H.qint_frac(G["out_q"][f]), H.qint_signed(G["out_q"][f]),
                               zo, K3["in_sl"][f][1], H.qint_frac(K3["in_q"][f]), H.qint_signed(K3["in_q"][f])))
        ao += K2["out_sl"][f][1]; bo += G["out_sl"][f][1]; zo += K3["in_sl"][f][1]
    B_TOT = bo
    AB = max(w for _, w in K3["out_sl"]) + int(math.ceil(math.log2(N)))
    rfields = [FieldSpec(o, w, H.qint_signed(K3["out_q"][f]), AB) for f, (o, w) in enumerate(K3["out_sl"])]
    NFO = len(rfields)
    ba = emit_bcast_add("iadd", fields)
    ilane = (f"module ilane (input wire [{XW+B_TOT-1}:0] pin, output wire [{K3['ob']-1}:0] model_out);\n"
             f" wire [{XW-1}:0] x=pin[{XW-1}:0]; wire [{B_TOT-1}:0] g=pin[{XW+B_TOT-1}:{XW}];\n"
             f" wire [{K2['ob']-1}:0] e1; wire [{K3['ib']-1}:0] av;\n"
             f" k2 u2(.model_inp(x),.model_out(e1)); iadd uba(.a_in(e1),.b_in(g),.z_out(av)); k3 u3(.model_inp(av),.model_out(model_out));\nendmodule\n")

    sim_cpp = H.render_harness("pass2", family="reduce")

    def build(P):
        """Assemble + verilate the folded interaction lane at fold factor P;
        return the simulator executable path."""
        la = LaneAssignment("r", 0, "MatMul", P, math.ceil(N / P), N, _lane_slots(N, P, math.ceil(N / P)), P * math.ceil(N / P) - N)
        fsm = ControlFSM(0, math.ceil(N / P), _sel_bits(math.ceil(N / P)), ("r",), {"r": tuple(range(math.ceil(N / P)))})
        reg = emit_folded_reduce(la, fsm, in_bits=XW, out_bits=K3["ob"], fields=rfields, kernel_module="ilane",
                                 kernel_in_port="pin", kernel_out_port="model_out", bcast_bits=B_TOT, name="pass2")
        b = work / f"p{P}"
        dut_v = "\n".join(f.read_text() for f in K2["files"] + K3["files"]) + "\n" + ba + ilane + reg.verilog
        return H.verilate(b, dut_v, sim_cpp, "pass2")

    rng = np.random.default_rng(2024)
    in_fr = [H.qint_frac(K2["in_q"][f]) for f in range(3)]
    samples = []
    for _ in range(ns):
        xw = [H.pack_lane([rng.integers(-32, 32) * 2.0 ** -in_fr[f] for f in range(3)], K2["in_sl"], in_fr)
              for _ in range(N)]
        gv = [rng.integers(0, 8) * G["out_q"][f][2] for f in range(NF)]
        gb = [0] * B_TOT
        for f in range(NF):
            off, w = fields[f].b_off, fields[f].b_bits
            raw = int(round(gv[f] * 2.0 ** fields[f].b_frac)) & ((1 << w) - 1)
            for bb in range(w):
                gb[off + bb] = (raw >> bb) & 1
        samples.append((xw, gb))

    def stdin_for(P):
        """Serialize the sample batch to the fold-P simulator's stdin format
        (N lane rows then the held bcast row, appended AFTER the lanes)."""
        T = math.ceil(N / P)
        header = [ns, N, P, T, XW, B_TOT, NFO, AB]
        return H.serialize_stdin(header, [xw for xw, gb in samples],
                                 tail_rows=[gb for xw, gb in samples])

    # Sweep fold factors including PADDED ones (P not dividing N=8): the mask-to-0
    # path (step*P+gi >= N) only fires when pad_lanes > 0, so a divisor-only sweep
    # ({8,4,2,1}) never exercises it. P=3 -> T=3, pad 1; P=5 -> T=2, pad 2.
    factors = [int(x) for x in argv[1:]] if len(argv) > 1 else [8, 4, 2, 3, 5]
    factors = sorted(set(f for f in factors if 1 <= f <= N))
    ref = max(factors)                                 # P=N spatial is the reference
    print(f"building fold factors {factors} (padded: "
          f"{[f for f in factors if (-(-N // f)) * f != N] or 'none'}), {ns} samples ...",
          flush=True)
    digests = {}
    for P in factors:
        T = math.ceil(N / P); pad = P * T - N
        exe = build(P)
        res = H.run_sim(exe, stdin_for(P))
        digests[P] = res.stdout.split()
        tag = f"pad {pad}" if pad else "no pad"
        print(f"  built + ran P={P} (T={T}, {tag})")
    # non-degeneracy: a stuck/constant design would pass fold-invariance vacuously,
    # so require the reference outputs to actually vary across the samples.
    H.assert_varied(digests[ref])
    ok, mism = H.fold_invariant(digests, ref)
    for P in factors:
        if P == ref:
            continue
        pad = P * math.ceil(N / P) - N
        print(f"{ns - mism[P]}/{ns} samples bit-identical (real interaction, "
              f"P={ref} vs P={P}{' [PADDED]' if pad else ''})")
    print("FOLD-INVARIANT AT SCALE (incl. padded fold factors):", ok)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
