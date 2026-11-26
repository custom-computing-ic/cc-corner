"""
DEMO: fold the ACTUAL JEDI-linear model through Graphite and compare to Alkaid.

This is the end-to-end Graphite-on-JEDI-linear demo. See README.md for the full
two-step flow (extract in the alkaid venv, then run this in the heterograph env):

    # step 1 (alkaid venv): extract the real model's graph + quantised weights
    ~/.venvs/alkaid/bin/python extract_graph.py <model.keras> graph_p8x3f
    # step 2 (heterograph env): fold it through Graphite, compare to Alkaid
    <heterograph-python> demo_graphite_jedi.py graph_p8x3f [alkaid_luts] [alkaid_latency]

Rebuilds the NN-IR 1:1 from the extracted graph (branch and all — a faithful
import of the real model, not a surrogate), maps each folded CMVM vertex to its
trained HGQ-quantised kernel, costs it through the calibrated Alkaid oracle, and
reports the fold design space vs Alkaid's measured fully-unrolled result.

Caveats (stated for the record): pre-place-and-route DA LUTs; input precision is
a fixed proxy; Graphite has no cross-graph subexpression sharing; reported
latency is a schedule-length proxy (not Alkaid's pipeline depth). The model,
topology, and trained weights are real.
"""
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))

from ir.nn import NN_IR
from optimisation.plan import FOLD_NS, annotate_folds
from lower.nn_to_op import LOWER_NN_TO_OP
from emit.alkaid_cost import AlkaidCostModel, alkaid_cost_fn, annotate_alkaid_cost, real_area_luts
from optimisation.scheduler import schedule
from optimisation.dse import DesignPoint, fold_to_fit
from ir.graph_import import build_nn_ir_from_graph, load_graph, weights_by_fold_vertex


def main(graph_dir: str, alkaid_luts=129752, alkaid_lat=16) -> int:
    """Fold the extracted JEDI-linear model through Graphite and compare to Alkaid.

    Args:
        graph_dir: dir holding the extract_graph.py output (graph.json + kernels).
        alkaid_luts: Alkaid's measured fully-unrolled LUT count (the baseline).
        alkaid_lat: Alkaid's measured latency (cycles), for the printout.

    Returns:
        0 on success, 1 on invalid NN-IR, 2 if the extracted graph is absent.
    """
    d = Path(graph_dir)
    if not (d / "graph.json").exists():
        print(f"No extracted graph at {d}/. Run step 1 first (alkaid venv):\n"
              f"  ~/.venvs/alkaid/bin/python extract_graph.py <model.keras> {d}")
        return 2
    spec, kernels = load_graph(d)

    g_nn, name_of = build_nn_ir_from_graph(spec, kernels)
    rep = NN_IR.validate(g_nn)
    if not rep.ok:
        print("NN-IR INVALID:\n", rep); return 1
    kind = NN_IR.analyze("topology_kind", g_nn).metrics["kind"]
    g_op = LOWER_NN_TO_OP.run(g_nn)
    N = spec["n_particles"]
    model = AlkaidCostModel()
    print(f"Graphite on ACTUAL {spec['model']} (topology: {kind}; N={N}); "
          f"alkaid avail: {model.available()}")

    points = []
    print(f"\n{'factor':>6} | {'P':>3} | {'T':>3} | {'REAL LUTs':>10} | {'latency':>8} | {'II':>4}")
    print("-" * 52)
    for factor in (1, 2, 4, 8):
        g_fold = annotate_folds(g_op, factor=factor)   # folding: Op-IR optimization
        wbn = weights_by_fold_vertex(g_op, g_fold, name_of, kernels)
        annotate_alkaid_cost(g_fold, model, weights_by_node=wbn)
        sch = schedule(g_fold, cost=alkaid_cost_fn)
        area = round(real_area_luts(g_fold))
        fs = next(g_fold.pmap[v][FOLD_NS] for v in g_fold.vertices
                  if g_fold.pmap[v].get("_type") == "MatMul"
                  and g_fold.pmap[v][FOLD_NS].get("fold_group") is not None)
        points.append(DesignPoint(factor, area, sch.length, sch.ii_proxy,
                                  sch.metrics()["throughput_proxy"], 1))
        print(f"{factor:>6} | {fs['lanes_P']:>3} | {fs['temporal_steps_T']:>3} | "
              f"{area:>10,} | {sch.length:>8} | {sch.ii_proxy:>4}")

    unrolled = next(p.area for p in points if p.factor == 1)
    print(f"\n{'=' * 60}")
    print("Alkaid (measured, fully-unrolled, bit-exact):"
          f" {alkaid_luts:>10,} LUTs, latency {alkaid_lat}")
    print(f"Graphite (fold=1, same model, calibrated est.):  {unrolled:>10,} LUTs")
    print(f"  -> ratio Graphite/Alkaid = {unrolled/alkaid_luts:.2f}")
    print("Graphite adds the fold frontier (Alkaid cannot):")
    for budget, label in [(int(alkaid_luts * 0.6), "60% of Alkaid"),
                          (int(alkaid_luts * 0.4), "40% of Alkaid")]:
        r = fold_to_fit(points, area_budget=budget)
        print(f"  budget {budget:>9,} ({label}) -> {r.summary()}")
    (d / "demo_graphite_jedi.json").write_text(json.dumps(
        {"points": [p.__dict__ for p in points], "alkaid_luts": alkaid_luts}, indent=2))
    return 0


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__); sys.exit(2)
    a_luts = int(sys.argv[2]) if len(sys.argv) > 2 else 129752
    a_lat = int(sys.argv[3]) if len(sys.argv) > 3 else 16
    sys.exit(main(sys.argv[1], a_luts, a_lat))
