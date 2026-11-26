"""Carved-kernel emit smoke: a per-lane kernel carved from the TRANSFORMER's
Op-IR graph emits real Verilog through the normal pipeline and simulates
bit-exact against Alkaid's ALIR reference interpreter (preservation tier).

    <heterograph-python> -m preservation.carve_emit [ns]

Carves the softmax collect segment (single-input per-lane kernel: scores row
-> attn row, incl. exp/inv LUTs and the feature-axis max/sum) and the
Linformer k-projection (weight-carrying), emits each via Alkaid's emitter
(graphite_side.build -> optimisation.plan.annotate_folds -> optimisation.regions.segment_op/
carve_segment -> lower.op_to_arch -> emit.alkaid), then checks the emitted
RTL against the ALIR reference interpreter. Needs the alkaid venv + verilator.

Divergence from the original bench script: it shelled out to a `rtl_probe.py`
(verilator RTL vs ALIR reference interpreter) that does NOT exist anywhere in
the tree — the original was therefore non-functional (the subprocess would
error and the check would report FAIL, never a real pass). This port performs
the SAME RTL-vs-reference self-consistency the probe was meant to, through the
shared harness bridge: it runs the emitted RTL (H.rtlmodel_predict) and the
ALIR reference interpreter (H.comblogic_eval) on ONE per-op input grid and
requires bit-exact agreement. The verdict (exact_rate == 1.0 for both kernels)
and the exit code (0 pass / 1 fail / 2 env-missing) are preserved.
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # repo root
from preservation import harness as H                             # noqa: E402


def _op_grid(in_qints, ns, *, seed=314):
    """Per-op input grid (NOT a uniform single-frac draw): each input column is
    sampled on its OWN qint grid as `op.qint.min + step*randint(0, n_levels)`.

    `in_qints` is the emitted CombLogic's per-input [min, max, step] list in
    buf order (as returned by the emit worker), so column c aligns with the
    reference interpreter's / RTL's input c. n_levels = round((max-min)/step)+1
    grid points, so the top index maps exactly onto `max`. Returns (ns, n_in).
    """
    rng = np.random.default_rng(seed)
    x = np.zeros((ns, len(in_qints)), dtype=np.float64)
    for c, (lo, hi, step) in enumerate(in_qints):
        n_levels = int(round((hi - lo) / step)) + 1
        x[:, c] = lo + step * rng.integers(0, n_levels, size=ns)
    return x


@H.guard_main
def main(argv):
    """Carve the softmax-collect lane + the Linformer k-projection from the
    transformer Op-IR, emit each via Alkaid, and check the emitted RTL against
    the ALIR reference interpreter (RTL-vs-reference self-consistency on a
    per-op input grid). Returns 0 if both kernels are bit-exact, else 1 (2 if
    the alkaid venv / verilator is missing)."""
    ns = int(argv[0]) if argv else 32
    H.require("verilator", "alkaid")

    sys.path.insert(0, str(H.TRANSFORMER))    # bench/transformer_jsc (graphite_side)
    from graphite_side import build
    from optimisation.plan import annotate_folds
    from optimisation.regions import segment_op, carve_segment
    from lower.op_to_arch import LOWER_OP_TO_ARCH
    from emit.alkaid import AlkaidEmitter

    em = AlkaidEmitter()
    work = H.JEDI / "out" / "carve_emit"
    shutil.rmtree(work, ignore_errors=True); work.mkdir(parents=True)

    targets = []
    g, _w, names = build(H.TRANSFORMER / "out" / "graph")
    v2n = {v: n for n, v in names.items()}
    g = annotate_folds(g, factor=4)
    sm = next(s for s in segment_op(g).segments if s.kind == "collect")
    targets.append(("softmax_lane", g, sm))

    gl, _wl, nl = build(H.TRANSFORMER / "out" / "graph_linformer", linformer=True)
    v2nl = {v: n for n, v in nl.items()}
    gl = annotate_folds(gl, factor=2)
    kseg = next(s for s in segment_op(gl).segments
                if s.kind == "collect" and s.N == 4
                and any(v2nl[v].startswith("mha_k") for v in s.vertices))
    targets.append(("kproj_lane", gl, kseg))

    ok = True
    for name, gg, seg in targets:
        ck = carve_segment(gg, seg, per_lane=True)
        ga = LOWER_OP_TO_ARCH.run(ck.graph)
        res = em.emit(ga, work / name, name, flavors=("verilog",), optimize=False)
        v = work / name / "rtl" / "src" / f"{name}.v"
        lines = v.read_text().count("\n") + 1 if v.exists() else 0

        # rtl_probe.py (RTL vs ALIR reference interpreter) is absent from the
        # tree; the harness bridge does the same self-consistency check. Run the
        # emitted RTL and the ALIR reference interpreter on ONE per-op input grid
        # (each input on its own qint grid) and require bit-exact agreement.
        prj = work / name / "rtl"
        x = _op_grid(res["in_qints"], ns)
        ref = H.comblogic_eval(prj / "model" / "comb.json.gz", x, backend="python")
        rtl = H.rtlmodel_predict(prj, x, prj_name=name, flavor="verilog")
        stats = H.compare(rtl, ref)
        exact = stats["exact_match_rate"]
        print(f"{name}: emitted {lines} lines; RTL-vs-reference self-consistency "
              f"-> exact_rate={exact} (max|err|={stats['max_abs_err']}, ns={ns})")
        ok &= exact == 1.0
    print("CARVED-KERNEL EMIT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
