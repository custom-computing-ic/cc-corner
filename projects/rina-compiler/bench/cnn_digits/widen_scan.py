"""
Scan a graph dump for wrap-prone edge quantizers; print the widening spec.

For the overflow-safe checkpoint patch (v2): a learned activation quantizer
narrower than its producer's true range WRAPS at runtime (HGQ default). That
is faithful — but Alkaid's optimize() mis-handles it (OQ-da-002), so kernels
containing such a quantizer fall back to multiplier emit and dominate DSP
usage. Widening the quantizer's int bits so it can never overflow removes the
hazard while only changing the function on inputs that would have wrapped.

Runs in the heterograph env against an extracted graph dir; prints JSON:
    {layer_name: {"needed_i": int, "needed_k": 0|1,
                  "n_wrap_scalars": int, "worst": [lo, hi]}}
per offending CONSUMER layer (the layer whose learned iq the quantizer is).
Per-layer, worst-scalar granularity: the patcher applies
i_c = max(i_c_learned, needed_i) per channel — conservative by a bit or two
on already-safe channels, monotone, and convergent under iteration.

Usage: python bench/cnn_digits/widen_scan.py <graph_dir>
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ir.graph_import import (build_nn_ir_from_graph, insert_edge_quantizers,
                             load_graph, stamp_values_on_op_consts)
from lower.nn_to_op import LOWER_NN_TO_OP
from lower.op_to_arch import LOWER_OP_TO_ARCH


def main(graph_dir: str) -> int:
    spec, kern = load_graph(graph_dir)
    g_nn, name_of = build_nn_ir_from_graph(spec, kern, qint_profile="learned")
    g = LOWER_NN_TO_OP.run(g_nn)
    insert_edge_quantizers(g, name_of, spec, kern)
    stamp_values_on_op_consts(g, name_of, kern)
    ga = LOWER_OP_TO_ARCH.run(g)

    out: dict[str, dict] = {}
    for v in ga.vertices:
        p = ga.pmap[v]
        if p.get("_type") != "Quantize":
            continue
        ins = list(ga.in_vx(v))
        if not ins:
            continue
        iv = ga.pmap[ins[0]].get("qiv")
        q = p.get("qint")
        if iv is None or q is None:
            continue
        lo, hi, _st = iv
        step = 2.0 ** -q["frac_bits"]
        qlo = -(2.0 ** q["int_bits"]) if q["signed"] else 0.0
        qhi = 2.0 ** q["int_bits"] - step
        if lo >= qlo and hi <= qhi:
            continue                        # cannot overflow — fine
        # provenance: arch Quantize -> op edge-Quantize -> consumer NN vertex
        op_v = p.get("provenance")
        nn_v = g.pmap[op_v].get("provenance")
        layer = name_of.get(nn_v, f"nn_v{nn_v}")
        need_k = 1 if (lo < 0 or q["signed"]) else 0
        need = 0
        if hi > 0:
            need = max(need, math.ceil(math.log2(hi + step)))
        if lo < 0:
            need = max(need, math.ceil(math.log2(-lo)))
        rec = out.setdefault(layer, {"needed_i": 0, "needed_k": 0,
                                     "n_wrap_scalars": 0,
                                     "worst": [0.0, 0.0]})
        rec["needed_i"] = max(rec["needed_i"], int(need))
        rec["needed_k"] = max(rec["needed_k"], need_k)
        rec["n_wrap_scalars"] += 1
        rec["worst"] = [min(rec["worst"][0], lo), max(rec["worst"][1], hi)]
    print(json.dumps(out, indent=2))
    return 0 if not out else 1     # exit 0 == overflow-free


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
