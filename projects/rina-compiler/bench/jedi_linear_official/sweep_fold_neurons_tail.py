"""(P,)Q SWEEP: yosys synth_ecp5 area of the neuron-tiled TAIL vs the fold Q.

Emits the real JEDI output tail (dense4->5->6->7) as a tiled chain
(`fold_dense.emit_folded_dense_chain`, real weights via
verify_fold_neurons_tail.build_specs) at a range of per-layer Q, runs
`yosys synth_ecp5` on each, and reports the area/latency curve.

This quantifies the LUT<->DSP see-saw of tiling: the DA-optimized *fused* tail is
0-DSP / high-LUT (Alkaid shift-adds over baked constants), but a neuron-tiled
tail uses RUNTIME-weight MACs (weights in a ROM), so it reintroduces real
multipliers (MULT18X18D) — fewer of them at low Q, at the cost of more cycles.
The question the sweep answers: does tiling shrink the tail's spatial LUT bulk
enough (and at what DSP/latency price) to matter for a small-FPGA fit.

    <heterograph-python> sweep_fold_neurons_tail.py [graph_dir] [Q,Q,...]

Needs the heterograph env + yosys (no alkaid venv; weights come from the graph).
"""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from optimisation.dense import emit_folded_dense_chain           # noqa: E402
from ir.graph_import import fold_pool_scales, load_graph     # noqa: E402
from verify_fold_neurons_tail import build_specs          # noqa: E402

_CELLS = ["MULT18X18D", "TRELLIS_FF", "CCU2C", "TRELLIS_COMB", "LUT4",
          "DP16KD", "PDPW16KD"]


def _synth(tmp: Path, ch, yosys: str) -> dict:
    tmp.mkdir(parents=True, exist_ok=True)
    (tmp / f"{ch.name}.v").write_text(ch.verilog)
    for fn, content in ch.memfiles.items():
        (tmp / fn).write_text(content)
    script = (f"read_verilog {ch.name}.v; "
              f"synth_ecp5 -top {ch.name}; stat")
    r = subprocess.run([yosys, "-q", "-p", script], cwd=tmp,
                       capture_output=True, text=True)
    if r.returncode != 0:
        return {"error": r.stderr[-400:]}
    counts = {}
    for cell in _CELLS:
        m = re.search(rf"\b{cell}\b\s+(\d+)", r.stdout)
        counts[cell] = int(m.group(1)) if m else 0
    return counts


def _analytical(specs, Q):
    """(physical multipliers, cycles) for global fold Q — EXACT from the chain
    structure (each layer L: min(Q,F_out) PEs x F_in multipliers; T=ceil(F_out/Q);
    chain latency = sum(arm + T) + 2). No synth needed; the fast, reliable curve.
    The whole point: this is the multiplier count a RUNTIME-weight tiled tail
    reintroduces — the ones DA-optimize (baked-constant shift-adds) had zeroed."""
    import math
    mults = cyc = 0
    for s in specs:
        Fout, Fin = len(s["W"]), len(s["W"][0])
        q = min(Q, Fout)
        mults += q * Fin
        cyc += 1 + math.ceil(Fout / q)
    return mults, cyc + 2


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    pos = [a for a in argv if not a.startswith("--")]
    do_synth = "--synth" in argv                    # yosys is SLOW on this design
    graph_dir = pos[0] if pos else str(HERE / "graph_p8x3f")
    qs = [int(q) for q in pos[1].split(",")] if len(pos) > 1 else [64, 16, 8, 4, 2, 1]
    spec, kernels = fold_pool_scales(*load_graph(graph_dir))
    specs, in_kif0 = build_specs(spec, kernels)
    slot0 = max(i + f + (1 if k else 0) for (k, i, f) in in_kif0)
    F_outs = [len(s["W"]) for s in specs]
    F_in_sum = sum(len(s["W"][0]) for s in specs)

    # ---- analytical multiplier/latency curve (exact, fast) -----------------
    print(f"tail dense4->7: {len(in_kif0)} -> {'->'.join(map(str, F_outs))}")
    print(f"{'Q':>4} {'mults':>7} {'cycles':>7} {'reuse':>6}")
    for Q in qs:
        m, c = _analytical(specs, Q)
        spatial_m, _ = _analytical(specs, max(F_outs))
        print(f"{Q:>4} {m:>7} {c:>7} {spatial_m / m:>5.1f}x")
    floor, _ = _analytical(specs, 1)
    print(f"\nneuron-tiling multiplier FLOOR (Q=1) = {floor} = sum(F_in) = {F_in_sum}")
    print("DA-optimized FUSED tail = 0 multipliers; ECP5-85 DSP budget = 156.")
    print("=> tiling reintroduces >156 multipliers even max-folded — the LUT<->DSP")
    print("   see-saw runs the WRONG way for the ECP5-85 fit (Artix-7 200T fits w/o it).")

    # ---- optional yosys synth (SLOW: ABC grinds on runtime-weight ROM+MAC) --
    if do_synth:
        yosys = shutil.which("yosys") or str(Path.home() / "oss-cad-suite/bin/yosys")
        tmp = Path("/tmp/sweep_fold_neurons_tail")
        if tmp.exists():
            shutil.rmtree(tmp)
        print(f"\n{'Q':>4} {'MULT':>6} {'LUT':>7} {'CCU2C':>7} {'FF':>6} {'BRAM':>5}")
        for Q in qs:
            for s in specs:
                s["Q"] = min(Q, len(s["W"]))
            ch = emit_folded_dense_chain(f"sweeptail_q{Q}", specs, x_bits=slot0,
                                         in_kif0=in_kif0)
            c = _synth(tmp / f"q{Q}", ch, yosys)
            if "error" in c:
                print(f"{Q:>4}  synth error: {c['error'][:120]}"); continue
            print(f"{Q:>4} {c['MULT18X18D']:>6} "
                  f"{c['TRELLIS_COMB'] or c['LUT4']:>7} {c['CCU2C']:>7} "
                  f"{c['TRELLIS_FF']:>6} {c['DP16KD'] + c['PDPW16KD']:>5}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
