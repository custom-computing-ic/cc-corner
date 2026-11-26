"""
Emit the ACTUAL JEDI-linear model as REAL Verilog through the Stage-7 bridge
(run in the HETEROGRAPH env):

    <heterograph-python> bench/jedi_linear_official/emit_rtl.py [graph_dir] \
        [--latency-cutoff N] [--out DIR]

Rebuilds the NN-IR 1:1 from the extracted graph (branch and all), lowers to
Op-IR, stamps the trained HGQ-quantised kernels AND batchnorm-fused biases
onto the Const vertices, scalar-expands to Arch-IR, and emits a complete
Verilog RTL project via Alkaid's RTLModel backend (Arch-IR -> CombLogic ->
Verilog, with Vivado/Quartus build scripts).

--fold P emits the FOLDED sequential network instead of the fully-unrolled
design: the whole JEDI pipeline as one self-contained `folded_jedi_p{P}.v` —
P per-particle PEs reused over T=ceil(8/P) steps, Graphite's fold wrapper +
per-feature requant + broadcast-add over real Alkaid DA kernels
(input->emb0(fold)->pool0->dense2->global->[emb0+emb1->+global->emb3](fold)->
pool1->dense4-7->out[5]). Verified fold-invariant end-to-end + formally for all
inputs + at 4096 samples by the preservation checks (`python -m evaluation
--group fold`); `--verify` self-checks fold-invariance in-band. Shares its
assembly with those checks via optimisation/network.py.

--latency-cutoff (default -1) controls pipelining, mirroring `alkaid convert
--latency-cutoff`: -1 emits a pure combinational design (no clock/XDC); a
positive value (e.g. 5) lets Alkaid pipeline into clocked stages and emit an
XDC clock constraint, so the project routes under the SAME timing target as
Alkaid's own emit (its 129,752-LUT reference used latency-cutoff 5, 5.0 ns).
Use --out to write to a distinct directory (default graphite_emit_p8x3f, or
graphite_emit_p8x3f_pipe when a positive cutoff is given) so the pipelined
emit does not clobber the verified combinational one.

Bit-exactness vs the trained Keras/HGQ reference IS established for the
combinational emit path: the evaluation checks `correctness_py` (ALIR reference
interpreter) and `rtl` (verilator simulation of the emitted Verilog) both record
exact_match_rate 1.0 / max_abs_err 0.0 on the p8x3f checkpoint. Pipelining
only inserts registers on the same datapath, so values are unchanged.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
_ROOT = HERE.parents[1]
sys.path.insert(0, str(_ROOT))

from ir.framework import stamp
from ir.nn import NN_IR
from ir.op import OP_IR
from lower.nn_to_op import LOWER_NN_TO_OP
from lower.op_to_arch import LOWER_OP_TO_ARCH
from emit.alkaid import AlkaidEmitter
from ir.graph_import import (build_nn_ir_from_graph, fold_pool_scales,
                          insert_edge_quantizers, load_graph,
                          stamp_values_on_op_consts)


def main(argv: list[str] | None = None) -> int:
    """Emit the JEDI-linear model as real RTL (see the module docstring for flags).

    Without `--fold`, emits the fully-unrolled combinational (or pipelined, with
    `--latency-cutoff N`) Verilog + Vitis HLS. With `--fold P`, emits the folded
    sequential network as one self-contained `.v`.

    Args:
        argv: CLI args (defaults to sys.argv[1:] via argparse).

    Returns:
        0 on success, 1 on invalid Op-IR, 2 on missing graph / biases / alkaid venv.
    """
    ap = argparse.ArgumentParser(description="Emit JEDI-linear as real Verilog + HLS")
    ap.add_argument("graph_dir", nargs="?", default=str(HERE / "graph_p8x3f"))
    ap.add_argument("--latency-cutoff", type=float, default=-1.0,
                    help="-1 = combinational; >0 = pipeline into clocked stages (+XDC)")
    ap.add_argument("--out", default=None,
                    help="output project dir (default depends on latency-cutoff)")
    ap.add_argument("--fold", type=int, default=None, metavar="P",
                    help="fold factor P (1..8): emit the FOLDED sequential network "
                         "(P PEs reused over T=ceil(8/P) steps) instead of the "
                         "fully-unrolled design")
    ap.add_argument("--optimize", action="store_true",
                    help="with --fold: run Alkaid's DA optimization on every kernel "
                         "(multiplierless shift-add datapaths; assembles via the "
                         "kernels' fixed-layout *_wrapper modules)")
    ap.add_argument("--cmvm", action="store_true",
                    help="with --fold --optimize: additionally enable the explicit "
                         "CMVM/da4ml subexpression-sharing pass")
    ap.add_argument("--fold-neurons", type=int, default=None, metavar="Q",
                    help="with --fold: also TILE the unfolded dense tail, computing "
                         "Q output neurons/cycle (reuse factor = width/Q). Q>=width "
                         "= today's fully-spatial tail. NOTE: annotation is recorded "
                         "+ validated now; the tiled-tail emit splice is pending "
                         "(chain emitter verified standalone in fold_dense.py)")
    ap.add_argument("--verify", nargs="?", const="gate", default=None,
                    choices=["gate", "warn"],
                    help="after emit, run the in-band model-free PRESERVATION check "
                         "(folded: fold-invariance vs a spatial re-emit, same "
                         "optimize/cmvm). Bare --verify GATES (fails the build on a "
                         "mismatch); --verify=warn only warns.")
    args = ap.parse_args(argv)
    graph_dir = args.graph_dir
    d = Path(graph_dir)
    if not (d / "graph.json").exists():
        print(f"No extracted graph at {d}/. Run first (alkaid venv):\n"
              f"  ~/.venvs/alkaid/bin/python extract_graph.py <model.keras> {d}")
        return 2
    spec, kernels = load_graph(d)
    spec, kernels = fold_pool_scales(spec, kernels)
    n_bias = sum(1 for k in kernels if k.endswith("__bias"))
    if n_bias == 0:
        print("kernels.npz has no biases — re-run extract_graph.py (it now dumps qbias)")
        return 2

    # ---- folded sequential emit (--fold P): the whole network as one .v ----
    if args.fold is not None:
        emitter = AlkaidEmitter()
        if not emitter.available():
            print("alkaid venv not available — cannot emit"); return 2
        from optimisation.network import emit_folded_network
        if args.fold < 1:
            print(f"--fold P must be >= 1 (got {args.fold})"); return 2
        if args.cmvm and not args.optimize:
            print("--cmvm requires --optimize"); return 2
        if args.fold_neurons is not None and args.fold_neurons < 1:
            print(f"--fold-neurons Q must be >= 1 (got {args.fold_neurons})"); return 2
        suffix = "_da" if args.optimize else ""
        out_dir = Path(args.out) if args.out else \
            HERE / "out" / f"graphite_folded_p{args.fold}{suffix}"
        meta = emit_folded_network(spec, kernels, args.fold, emitter,
                                   out_dir / "kernels", out_dir=out_dir,
                                   optimize=args.optimize, cmvm=args.cmvm,
                                   neurons_per_step=args.fold_neurons,
                                   latency_cutoff=args.latency_cutoff)
        if args.latency_cutoff > 0:
            print(f"  pipelined per-lane kernels (latency-cutoff "
                  f"{args.latency_cutoff:g}): pass lane latencies "
                  f"{meta['pass_latency']} — folded schedule T+L per pass")
        if meta.get("neuron_fold"):
            nf = meta["neuron_fold"]
            print(f"  --fold-neurons Q={nf['Q']}: neuron-fold annotation recorded + "
                  f"validated on {nf['tiled_dense_vertices']} unfolded dense vertices; "
                  f"tiled-tail emit splice is PENDING (output tail is still un-tiled)")
        N, P, T = meta["N"], meta["P"], meta["T"]
        pad = P * T - N
        if P > N:
            print(f"  warning: P={P} exceeds N={N} — {P - N} lanes are always padding "
                  f"(degenerate; P in [1, {N}] is the meaningful range)")
        vlines = meta["verilog"].count("\n") + 1
        da = (" DA-optimized" + ("+cmvm" if args.cmvm else "")) if args.optimize else ""
        print(f"FOLDED network (P={P}, T={T}, N={N}, pad_lanes={pad}){da}: "
              f"{vlines:,} lines -> {meta['verilog_path']}")
        print(f"  top module `{meta['top']}`, out[{meta['out_features']}]; "
              f"Graphite emitter (fold FSM/holding regs/muxing/requant/broadcast-add) "
              f"over per-lane PE kernels from Alkaid's emitter")
        # What is verified: (1) FOLD-INVARIANCE (folding is function-preserving)
        # and (2) BIT-EXACTNESS to Keras (the folded assembly's out[5] matches the
        # trained model), the latter via the per-feature edge quantizers carried
        # through all six inter-kernel edges (fold_network.py + fold_lane.py).
        pad_note = ("this P pads (does not divide N); the pad-lane path is covered by "
                    "the preservation fold_scale / fold_network checks at P=3,5"
                    if pad else "this P divides N (no padding)")
        print(f"  fold-invariance: `python -m evaluation --group fold` (preservation "
              f"fold_equiv formal-BMC + fold_scale 4096-sample real kernels + fold_network "
              f"whole-network); {pad_note}")
        print("  bit-exact to Keras: `python -m evaluation fold_network_keras` "
              "(256/256, max|err| 0.0) — per-feature edge quants on all six inter-kernel "
              "edges. Or `emit_rtl ... --verify` to self-check fold-invariance in-band.")
        if args.verify:
            from preservation.stage import verify_folded
            if not verify_folded(meta, spec, kernels, emitter, optimize=args.optimize,
                                 cmvm=args.cmvm, mode=args.verify):
                return 1
        return 0

    # learned: rounding points + widths from the model's own trained input
    # quantizers (the proxy profile truncates catastrophically in emitted
    # hardware; blanket-wide overflows the 64-bit interpreter).
    g_nn, name_of = build_nn_ir_from_graph(spec, kernels,
                                           qint_profile="learned")
    assert NN_IR.validate(g_nn).ok
    g_op = LOWER_NN_TO_OP.run(g_nn)
    stamped = stamp_values_on_op_consts(g_op, name_of, kernels)
    n_q = insert_edge_quantizers(g_op, name_of, spec, kernels)
    stamp(g_op, OP_IR)
    rep = OP_IR.validate(g_op)
    if not rep.ok:
        print("Op-IR INVALID after value stamping / edge quantizers:\n", rep)
        return 1
    n_kern = sum(1 for k in kernels
                 if "__" not in k)
    print(f"{spec['model']}: stamped {stamped} Const tensors "
          f"({n_kern} kernels + {n_bias} biases), "
          f"{n_q} per-element edge quantizers inserted")

    emitter = AlkaidEmitter()
    if not emitter.available():
        print("alkaid venv not available — cannot emit")
        return 2
    g_arch = LOWER_OP_TO_ARCH.run(g_op)
    lat = args.latency_cutoff
    default_out = "graphite_emit_p8x3f_pipe" if lat > 0 else "graphite_emit_p8x3f"
    out_dir = Path(args.out) if args.out else HERE / "out" / default_out
    mode = f"pipelined (latency-cutoff {lat:g})" if lat > 0 else "combinational"
    print(f"Arch-IR: {len(g_arch.vertices)} scalar vertices -> emitting "
          f"{mode} Verilog + Vitis HLS C++ via Alkaid backends ...")
    res = emitter.emit(g_arch, out_dir, "jedi_linear_graphite",
                       flavors=("verilog", "vitis"), cmvm=True,
                       latency_cutoff=lat)
    print(f"RTL:  {len(res['verilog_files'])} files, "
          f"{res['verilog_lines']:,} lines -> {out_dir}/rtl/")
    print(f"HLS:  {len(res.get('hls_files', []))} files, "
          f"{res.get('hls_lines', 0):,} lines -> {out_dir}/hls/")
    print(f"metrics (Alkaid surrogate model): {res['luts']:,.0f} LUTs, "
          f"{res['comb_delay_ns']:.1f} ns combinational delay, "
          f"{res['n_ops']:,} ALIR ops")
    if args.verify:
        from preservation.stage import note_unrolled
        note_unrolled(lat)
    return 0


if __name__ == "__main__":
    sys.exit(main())
