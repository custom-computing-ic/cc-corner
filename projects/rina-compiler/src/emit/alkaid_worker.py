"""
Alkaid-venv worker for the emit bridge. NOT importable from the heterograph
env — run via subprocess by `arch_to_alkaid.AlkaidEmitter`:

    ~/.venvs/alkaid/bin/python alkaid_emit_worker.py < payload.json

Payload: {"mode": "execute"|"emit", "spec": <arch_to_alir_spec dict>,
          "inputs": [...]?, "out_dir": str?, "module_name": str?,
          "latency_cutoff": float?, "flavors": ["verilog", "vitis"]?}

Rebuilds the spec as an `alkaid.types.CombLogic` (real ALIR), runs Alkaid's
`add_surrogate` pass so every op carries REAL analytical cost/latency (the
same white-box model `alkaid convert` reports), optionally executes it with
Alkaid's ALIR interpreter, and emits through Alkaid's backends:
`RTLModel` (flavor "verilog") and/or `HLSModel` (flavor "vitis", HLS C++).

Result always includes the design metrics: `luts` (comb.cost),
`comb_delay_ns` (max output path latency) — combinational, so no reg bits.
"""
from __future__ import annotations

import contextlib
import json
import sys
from pathlib import Path

# This file runs as a standalone script (`python emit/alkaid_worker.py`), so
# Python puts emit/ itself on sys.path — where the sibling emit/alkaid.py
# would SHADOW the real `alkaid` package installed in the venv. Drop the
# script dir before importing; the worker must only see venv packages.
_here = Path(__file__).resolve().parent
sys.path = [p for p in sys.path if p and Path(p).resolve() != _here]

import numpy as np

from alkaid.types import CombLogic, Op, QInterval
from alkaid.trace.fixed_variable import LookupTable

# Table semantics per the HGQ2 softmax decomposition: stable softmax feeds
# x = max - score >= 0 into 'exp' (so the table stores exp(-x)); 'inv' is the
# reciprocal of the exp-sum, guarded at zero.
# exp is capped just below 1.0: to_spec infers the table's integer width from
# its values, and an exact 1.0 at the boundary wraps to 0 under ALIR's wrap
# overflow semantics. The 2^-10 cap error is far below table output precision.
#
# 'exp'/'inv' are the legacy transformer-bench pair and stay byte-identical
# (verified designs depend on their exact content). The HGQ2-faithful family
# for imported trained models (all take `params`):
#   sigmoid / tanh          the keras float functions, no guards
#   exp_neg(scaler)         exp(-x * scaler) — QSoftmax's exp table, NO cap
#                           (HGQ has none; the oq's SAT clip is the only rail)
#   inv_eps(eps)            1 / (x + eps)   — QSoftmax's reciprocal (eps=1e-7)
TABLE_FNS = {
    "exp": lambda x, **_: np.minimum(np.exp(-x), 1.0 - 2.0**-10),
    "inv": lambda x, **_: 1.0 / np.maximum(
        x, np.min(x[x > 0]) if (x > 0).any() else 1.0),
    "sigmoid": lambda x, **_: 1.0 / (1.0 + np.exp(-x)),
    "tanh": lambda x, **_: np.tanh(x),
    "exp_neg": lambda x, scaler=1.0, **_: np.exp(-x * scaler),
    "inv_eps": lambda x, eps=1e-7, **_: 1.0 / (x + eps),
}


def build_table(rec: dict) -> LookupTable:
    """Build an Alkaid LookupTable for a table record, gridded to its output qint."""
    lo, hi, step = rec["qint_in"]
    n = int(round((hi - lo) / step)) + 1
    xs = lo + step * np.arange(n)
    values = TABLE_FNS[rec["fn"]](xs, **(rec.get("params") or {}))
    values = np.asarray(values, dtype=np.float64)
    if rec.get("qint_out"):
        # Quantize content to the Lookup's DECLARED output grid (round+clip).
        # The RTL memfile is written at the LookupTable's INFERRED width
        # (sum(table.spec.out_kif), from the raw float values) while the ROM
        # port reads the op's DECLARED width — raw float64 values (e.g. exp/
        # 1/x irrationals, or 'inv' guarded out-of-range entries) infer a far
        # wider spec, so $readmemh truncates every entry to garbage. Values
        # already on the declared grid make the inferred spec == declared,
        # the ROM encoding exact, and the reference interpreter identical.
        #
        # The gridding rule is the record's round/overflow mode pair, via the
        # `quantizers` package (present in this venv — HGQ's own reference
        # semantics, incl. SAT_SYM's symmetric rail and RND's half-up ties).
        # Records without modes keep the historical np.round+np.clip, which
        # IS RND_CONV+SAT — bit-compatible with every existing design, and
        # exactly what QSoftmax's table oq forces.
        olo, ohi, ostep = rec["qint_out"]
        rnd, ovf = rec.get("round"), rec.get("overflow")
        if rnd and ovf and (rnd, ovf) != ("RND_CONV", "SAT"):
            from quantizers.fixed_point.fixed_point_ops_np import \
                get_fixed_quantizer_np
            # (k, i, f) reconstructed from the declared interval: the emit
            # bridge builds qint_out from a QInt, so hi = 2^i - 2^-f exactly.
            f = int(round(-np.log2(ostep)))
            k = 1 if olo < 0 else 0
            i = int(round(np.log2(ohi + ostep)))
            values = np.asarray(
                get_fixed_quantizer_np(rnd, ovf)(values, k, i, f),
                dtype=np.float64)
        else:
            values = np.clip(np.round(values / ostep) * ostep, olo, ohi)
    return LookupTable(values)


_REF_BOTH = {0, 1, 7, 10}
_REF_ID0 = {0, 1, 2, 3, 4, 7, 8, 10, -2}


def _expand_cmvm_v2(spec: dict) -> tuple[list[dict], list[int], list[int], list[bool], int]:
    """CMVM expansion with PENDING-PROJECTION FOLDING (splice v2).

    Fragment out-projections (shift s, neg n) are carried symbolically as
    value triplets (op_id, s, n) with true = raw * 2^s * (-1)^n, and folded
    into consumers instead of materialised: AddSub port-1 shift fields
    (swapping commutative ports when needed), fragment-internal shift-adds
    (closed form: result keeps port-0's pending), and the comb's native
    out_shifts/out_negs. Materialising a zero+shift add is the last-resort
    fallback ONLY — Alkaid's Verilog codegen mis-generates that construct
    (SELRANGE), which is what broke RTL-level bit-exactness in splice v1.

    Returns (ops, out_idxs, out_shifts, out_negs, n_materialised).
    """
    regions = spec.get("cmvm_regions") or []
    from alkaid.cmvm import cmvm_solve

    solved: dict = {}
    final: list[dict] = []
    alias: dict[int, tuple] = {}          # spec idx -> (id, p, n)
    row_outs: dict[tuple, list[tuple]] = {}
    n_mat = 0

    def emit(d: dict) -> int:
        """Append op dict `d` to the final list; return its index."""
        final.append(d)
        return len(final) - 1

    def materialize(t: tuple) -> int:
        """Force a pending triplet into a real value (fallback; counted)."""
        nonlocal n_mat
        id_, p, n = t
        if not p and not n:
            return id_
        n_mat += 1
        q = final[id_]["qint"]
        lo, hi, st = q
        if n:
            id_ = emit({"id0": id_, "id1": -1, "opcode": -2, "data": 0,
                        "qint": [-hi, -lo, st]})
            lo, hi = -hi, -lo
        if p:
            z = emit({"id0": -1, "id1": -1, "opcode": 5, "data": 0,
                      "qint": [0.0, 3.0, 1.0]})
            s2 = 2.0 ** p
            id_ = emit({"id0": z, "id1": id_, "opcode": 0, "data": p,
                        "qint": [lo * s2, hi * s2, st * s2]})
        return id_

    def fold_addsub(a: tuple, b: tuple, opcode: int, d: int, q: list) -> tuple:
        """Emit an add/sub over pending triplets; result pending = port-0's.
        v = A op B*2^d = (-1)^na 2^pa [a op' b * 2^(d+pb-pa)]

        The emitted op's interval is FORWARD-PROPAGATED from its raw operand
        intervals (Alkaid's own convention), NOT the solver's true-value
        interval transformed by the pending negation/shift. A transformed
        interval is value-exact but can demand one more integer bit than the
        operands imply (e.g. (-2^k+s, +2^k) after negation) — and Alkaid's
        shift_adder codegen sizes its accumulator from OPERAND widths, so
        such an op selects a nonexistent top bit and the RTL sign bit reads
        garbage. Forward intervals provably fit the accumulator."""
        ida, pa, na = a
        idb, pb, nb = b
        sub = (opcode == 1) ^ na ^ nb
        d2 = d + pb - pa
        qa = final[ida]["qint"]
        qb = final[idb]["qint"]
        s2 = 2.0 ** d2
        b0, b1 = qb[0] * s2, qb[1] * s2
        if sub:
            b0, b1 = -b1, -b0
        q2 = [qa[0] + b0, qa[1] + b1, min(qa[2], qb[2] * s2)]
        rid = emit({"id0": ida, "id1": idb, "opcode": 1 if sub else 0,
                    "data": d2, "qint": q2})
        return (rid, pa, na)

    def frag_for(r: int, row_i: int):
        """Solved DA fragment(s) for region `r` row `row_i`, cached by (r, in_qivs)."""
        qivs = tuple(tuple(q) for q in regions[r]["rows"][row_i]["in_qivs"])
        key = (r, qivs)
        if key not in solved:
            kernel = np.array(regions[r]["kernel"], dtype=np.float32)
            pipe = cmvm_solve(kernel, qintervals=[tuple(q) for q in qivs])
            solved[key] = list(getattr(pipe, "solutions", None) or [pipe])
        return solved[key]

    def instantiate(r: int, row_i: int, inputs: list[tuple]) -> list[tuple]:
        """Splice a row's DA fragment, threading pending (shift, neg) triplets."""
        cur_in = list(inputs)
        for comb_f in frag_for(r, row_i):
            local: dict[int, tuple] = {}
            for fi, fop in enumerate(comb_f.ops):
                q = [float(fop.qint.min), float(fop.qint.max),
                     float(fop.qint.step)]
                if fop.opcode == -1:
                    sh = int(comb_f.inp_shifts[fop.id0]) \
                        if comb_f.inp_shifts else 0
                    id_, p, n = cur_in[fop.id0]
                    local[fi] = (id_, p + sh, n)
                elif fop.opcode in (0, 1):
                    local[fi] = fold_addsub(local[fop.id0], local[fop.id1],
                                            fop.opcode, int(fop.data), q)
                elif fop.opcode == -2:
                    id_, p, n = local[fop.id0]
                    local[fi] = (id_, p, not n)   # negation is metadata
                else:
                    # other opcodes: operands must be real values
                    id0 = materialize(local[fop.id0]) if fop.id0 >= 0 \
                        and fop.opcode in _REF_ID0 else fop.id0
                    id1 = materialize(local[fop.id1]) if fop.id1 >= 0 \
                        and fop.opcode in _REF_BOTH else fop.id1
                    data = int(fop.data)
                    if fop.opcode == 6:
                        lo_, hi_ = data & 0xFFFFFFFF, data >> 32
                        data = (materialize(local[lo_]) & 0xFFFFFFFF) | (hi_ << 32)
                    local[fi] = (emit({"id0": id0, "id1": id1,
                                       "opcode": fop.opcode, "data": data,
                                       "qint": q}), 0, False)
            outs: list[tuple] = []
            for col, oi in enumerate(comb_f.out_idxs):
                if oi == -1:
                    z = emit({"id0": -1, "id1": -1, "opcode": 5, "data": 0,
                              "qint": [0.0, 3.0, 1.0]})
                    outs.append((z, 0, False))
                    continue
                id_, p, n = local[oi]
                outs.append((id_, p + int(comb_f.out_shifts[col]),
                             n ^ bool(comb_f.out_negs[col])))
            cur_in = outs
        return cur_in

    for si, op in enumerate(spec["ops"]):
        if op["opcode"] == 100:
            r, row_i, col = op["region"], op["row"], op["col"]
            key = (r, row_i)
            if key not in row_outs:
                ins = [alias[j] for j in regions[r]["rows"][row_i]["input_idx"]]
                row_outs[key] = instantiate(r, row_i, ins)
            alias[si] = row_outs[key][col]
            continue
        d = dict(op)
        oc = d["opcode"]
        if oc in (0, 1):
            a = alias[d["id0"]]
            b = alias[d["id1"]]
            if a[1] == 0 and not a[2]:
                d["id0"], d["id1"] = a[0], b[0]
                d["data"] = int(d["data"]) + b[1]
                if b[2]:
                    oc = 1 - oc
            elif oc == 0 and d["data"] == 0 and b[1] == 0 and not b[2]:
                # commutative swap: pending value moves to port 1
                d["id0"], d["id1"] = b[0], a[0]
                d["data"] = a[1]
                if a[2]:
                    oc = 1
            else:
                d["id0"], d["id1"] = materialize(a), materialize(b)
            d["opcode"] = oc
            # forward-propagate the interval from the RAW operands (see
            # fold_addsub): after pending folds the original true-domain
            # interval can be wider than the operands imply, which makes
            # Alkaid's shift_adder codegen select a nonexistent top bit.
            qa = final[d["id0"]]["qint"]
            qb = final[d["id1"]]["qint"]
            s2 = 2.0 ** int(d["data"])
            b0, b1 = qb[0] * s2, qb[1] * s2
            if oc == 1:
                b0, b1 = -b1, -b0
            d["qint"] = [qa[0] + b0, qa[1] + b1, min(qa[2], qb[2] * s2)]
        elif oc in _REF_ID0 and d["id0"] >= 0:
            d["id0"] = materialize(alias[d["id0"]])
            if oc in _REF_BOTH and d["id1"] >= 0:
                d["id1"] = materialize(alias[d["id1"]])
        alias[si] = (emit(d), 0, False)

    # Forward-tighten every value-preserving op's interval from its (already
    # tightened) operands. After splicing, declared intervals derived from
    # the naive chains can be wider than the fragment-fed operands imply —
    # and Alkaid's codegen sizes internal datapaths from OPERANDS, so a
    # wider declared output selects a nonexistent top bit (garbage sign bit
    # in RTL). Forward intervals provably fit; values are unchanged.
    for d in final:
        oc = d["opcode"]
        if oc in (0, 1):
            qa = final[d["id0"]]["qint"]
            qb = final[d["id1"]]["qint"]
            s2 = 2.0 ** int(d["data"])
            b0, b1 = qb[0] * s2, qb[1] * s2
            if oc == 1:
                b0, b1 = -b1, -b0
            d["qint"] = [qa[0] + b0, qa[1] + b1, min(qa[2], qb[2] * s2)]
        elif oc == 2:
            qa = final[d["id0"]]["qint"]
            d["qint"] = [max(0.0, qa[0]), max(0.0, qa[1]), qa[2]]
        elif oc == -2:
            qa = final[d["id0"]]["qint"]
            d["qint"] = [-qa[1], -qa[0], qa[2]]
        elif oc == 3:
            # cap the quantize at its (tightened) input: grid no finer than
            # the input's, range no wider — Alkaid's codegen forbids
            # widening quantizes (esp. over unsigned values)
            import math
            qa = final[d["id0"]]["qint"]
            lo, hi, st = d["qint"]
            st_e = max(st, qa[2])
            lo_e = max(lo, math.floor(round(qa[0] / st_e, 9)) * st_e)
            hi_e = min(hi, math.floor(round(qa[1] / st_e, 9)) * st_e)
            if hi_e >= lo_e:
                d["qint"] = [lo_e, hi_e, st_e]

    out_idxs, out_shifts, out_negs = [], [], []
    for i, oi in enumerate(spec["out_idxs"]):
        id_, p, n = alias[oi]
        n ^= bool(spec["out_negs"][i])
        if n:
            # the Verilog codegen asserts out_negs are all False — realise
            # the negation as a native opcode -2 (codegen-supported; only
            # zero+shift ADDS are the fragile construct)
            q = final[id_]["qint"]
            lo, hi, st = q
            id_ = emit({"id0": id_, "id1": -1, "opcode": -2, "data": 0,
                        "qint": [-hi, -lo, st]})
        out_idxs.append(id_)
        out_shifts.append(int(spec["out_shifts"][i]) + p)
        out_negs.append(False)
    return final, out_idxs, out_shifts, out_negs, n_mat


def expand_cmvm(spec: dict) -> tuple[list[dict], list[int]]:
    """Expand ``cmvm_out`` placeholders (opcode 100): each const-weight
    MatMul row recorded by the Graphite lowering is solved with Alkaid's DA
    solver and the resulting shift-add fragment spliced in place of the
    naive multipliers. Returns (final op dicts, remapped out_idxs)."""
    regions = spec.get("cmvm_regions") or []
    if not regions:
        return spec["ops"], list(spec["out_idxs"])

    from alkaid.cmvm import cmvm_solve

    solved: dict = {}
    final: list[dict] = []
    alias: dict[int, int] = {}
    row_outs: dict[tuple, list[int]] = {}

    def emit(d: dict) -> int:
        """Append op dict `d` to the final list; return its index."""
        final.append(d)
        return len(final) - 1

    def frag_for(r: int, row_i: int):
        """Solved DA fragment(s) for region `r` row `row_i`, cached by (r, in_qivs)."""
        qivs = tuple(tuple(q) for q in regions[r]["rows"][row_i]["in_qivs"])
        key = (r, qivs)
        if key not in solved:
            kernel = np.array(regions[r]["kernel"], dtype=np.float32)
            pipe = cmvm_solve(kernel, qintervals=[tuple(q) for q in qivs])
            solved[key] = list(getattr(pipe, "solutions", None) or [pipe])
        return solved[key]

    def instantiate(r: int, row_i: int, input_ids: list[int]) -> list[int]:
        """Splice a row's DA fragment, materialising input shifts as zero-adds."""
        cur_in = list(input_ids)
        for comb_f in frag_for(r, row_i):
            local: dict[int, int] = {}
            shifted: dict[int, int] = {}   # input j -> pre-shifted final id

            def read_of(j: int, q: list) -> int:
                """Fragment input `j` with its inp_shift applied (no quantize)."""
                # ALIR applies inp = inp * 2^inp_shifts before READs. NO
                # quantize here: Pipeline chains stages with quantize=False
                # (exact value handoff) — an inserted quantize wraps/rounds
                # values the solver expects to flow through exactly.
                sh = int(comb_f.inp_shifts[j]) if comb_f.inp_shifts else 0
                src = cur_in[j]
                if not sh:
                    return src
                if j not in shifted:
                    z = emit({"id0": -1, "id1": -1, "opcode": 5, "data": 0,
                              "qint": [0.0, 3.0, 1.0]})
                    s2 = 2.0 ** sh
                    src_q = final[src]["qint"]
                    shifted[j] = emit({"id0": z, "id1": src, "opcode": 0,
                                       "data": sh,
                                       "qint": [src_q[0] * s2, src_q[1] * s2,
                                                src_q[2] * s2]})
                return shifted[j]

            for fi, fop in enumerate(comb_f.ops):
                q = [float(fop.qint.min), float(fop.qint.max), float(fop.qint.step)]
                if fop.opcode == -1:   # READ j -> quantize(the actual operand)
                    local[fi] = read_of(fop.id0, q)
                    continue
                id0, id1, data = fop.id0, fop.id1, int(fop.data)
                if fop.opcode in _REF_ID0 and id0 >= 0 and fop.opcode != 4:
                    id0 = local[id0]
                if fop.opcode in _REF_BOTH and id1 >= 0:
                    id1 = local[id1]
                if fop.opcode == 4:
                    id0 = local[id0]
                if fop.opcode == 6:    # mux: condition ref lives in data_low
                    lo, hi = data & 0xFFFFFFFF, data >> 32
                    data = (local[lo] & 0xFFFFFFFF) | (hi << 32)
                local[fi] = emit({"id0": id0, "id1": id1, "opcode": fop.opcode,
                                  "data": data, "qint": q})
            outs: list[int] = []
            for col, oi in enumerate(comb_f.out_idxs):
                if oi == -1:   # ALIR: out_idx -1 is a constant-zero output
                    outs.append(emit({"id0": -1, "id1": -1, "opcode": 5,
                                      "data": 0, "qint": [0.0, 3.0, 1.0]}))
                    continue
                fid = local[oi]
                q = comb_f.ops[oi].qint
                lo, hi, st = float(q.min), float(q.max), float(q.step)
                if comb_f.out_negs[col]:
                    fid = emit({"id0": fid, "id1": -1, "opcode": -2, "data": 0,
                                "qint": [-hi, -lo, st]})
                    lo, hi = -hi, -lo
                sh = int(comb_f.out_shifts[col])
                if sh:
                    z = emit({"id0": -1, "id1": -1, "opcode": 5, "data": 0,
                              "qint": [0.0, 3.0, 1.0]})
                    s2 = 2.0 ** sh
                    fid = emit({"id0": z, "id1": fid, "opcode": 0, "data": sh,
                                "qint": [lo * s2, hi * s2, st * s2]})
                outs.append(fid)
            cur_in = outs   # multi-stage pipelines chain stage outputs
        return cur_in

    for si, op in enumerate(spec["ops"]):
        if op["opcode"] == 100:
            r, row_i, col = op["region"], op["row"], op["col"]
            key = (r, row_i)
            if key not in row_outs:
                in_ids = [alias[j]
                          for j in regions[r]["rows"][row_i]["input_idx"]]
                row_outs[key] = instantiate(r, row_i, in_ids)
            alias[si] = row_outs[key][col]
            continue
        d = dict(op)
        oc = d["opcode"]
        if oc in _REF_ID0 and d["id0"] >= 0 and oc != -1:
            d["id0"] = alias[d["id0"]]
        if oc in _REF_BOTH and d["id1"] >= 0:
            d["id1"] = alias[d["id1"]]
        alias[si] = emit(d)
    return final, [alias[i] for i in spec["out_idxs"]]


def build_comb(spec: dict) -> CombLogic:
    """Rebuild the spec as a real Alkaid CombLogic, expanding any CMVM regions."""
    tables = tuple(build_table(t) for t in spec.get("tables", []))
    if spec.get("cmvm_regions"):
        ops_d, out_idxs, out_shifts, out_negs, n_mat = _expand_cmvm_v2(spec)
        if n_mat:
            print(f"[emit worker] WARNING: {n_mat} pending projections "
                  f"materialised as zero-adds (RTL-codegen-fragile construct)",
                  file=sys.stderr)
    else:
        ops_d, out_idxs = spec["ops"], list(spec["out_idxs"])
        out_shifts = list(spec["out_shifts"])
        out_negs = list(spec["out_negs"])
    ops = [
        Op(o["id0"], o["id1"], o["opcode"], o["data"],
           QInterval(*o["qint"]), 0.0, 0.0)
        for o in ops_d
    ]
    return CombLogic(
        shape=tuple(spec["shape"]),
        inp_shifts=list(spec["inp_shifts"]),
        out_idxs=out_idxs,
        out_shifts=out_shifts,
        out_negs=out_negs,
        ops=ops,
        carry_size=1,
        adder_size=1,
        lookup_tables=tables or None,
    )


def result_meta_latency(rtl_dir: Path) -> int:
    """Stage count of the just-written RTL (0 when combinational)."""
    try:
        return json.loads((rtl_dir / "metadata.json").read_text()).get("latency") or 0
    except Exception:
        return 0


_AB_SIM = r"""
#include "V%TOP%.h"
#include "verilated.h"
#include <cstdio>
#include <cstdint>
#include <vector>
#include <type_traits>
static V%TOP%* d;
static void tk(){d->clk=0;d->eval();d->clk=1;d->eval();}
template<typename T,typename std::enable_if<std::is_integral<T>::value,int>::type=0> void clr(T&s){s=0;}
template<typename T,typename std::enable_if<!std::is_integral<T>::value,int>::type=0> void clr(T&s){for(int i=0;i<(int)(sizeof(s)/4);i++)s[i]=0;}
template<typename T,typename std::enable_if<std::is_integral<T>::value,int>::type=0> void p1b(T&s,int b){s=(T)(s|((unsigned long long)1<<b));}
template<typename T,typename std::enable_if<!std::is_integral<T>::value,int>::type=0> void p1b(T&s,int b){s[b/32]|=(1U<<(b%32));}
template<typename T,typename std::enable_if<std::is_integral<T>::value,int>::type=0> unsigned long long gv(const T&s,int lo,int w){unsigned long long m=(w>=64)?~0ULL:((1ULL<<w)-1);return(((unsigned long long)s)>>lo)&m;}
template<typename T,typename std::enable_if<!std::is_integral<T>::value,int>::type=0> unsigned long long gv(const T&s,int lo,int w){unsigned long long v=0;for(int b=0;b<w;b++)if((s[(lo+b)/32]>>((lo+b)%32))&1U)v|=(1ULL<<b);return v;}
int main(int c,char**v){Verilated::commandArgs(c,v);
  int NS,NI,NO,TICKS; if(scanf("%d %d %d %d",&NS,&NI,&NO,&TICKS)!=4) return 2;
  std::vector<int> ilo(NI),iw(NI),olo(NO),ow(NO);
  for(int k=0;k<NI;k++) if(scanf("%d %d",&ilo[k],&iw[k])!=2) return 2;
  for(int k=0;k<NO;k++) if(scanf("%d %d",&olo[k],&ow[k])!=2) return 2;
  d=new V%TOP%;
  for(int s=0;s<NS;s++){
    clr(d->model_inp);
    for(int k=0;k<NI;k++){ unsigned long long code; if(scanf("%llu",&code)!=1) return 2;
      for(int b=0;b<iw[k];b++) if((code>>b)&1ULL) p1b(d->model_inp, ilo[k]+b); }
    d->clk=0; d->eval();
    for(int t=0;t<TICKS;t++) tk();
    for(int k=0;k<NO;k++) printf("%llu ", gv(d->model_out, olo[k], ow[k]));
    printf("\n");
  }
  return 0;}
"""


def _rtl_ab_check(rtl_dir: Path, module: str, result: dict,
                  xs: "np.ndarray", want: "np.ndarray", stages: int) -> int:
    """A/B the emitted pipelined `{module}_wrapper` RTL against the comb
    reference outputs `want` on samples `xs` (both in float value space).

    Returns the number of mismatching output-slot values (0 = bit-exact).
    Any infrastructure failure (verilator missing, build/run error) also
    returns nonzero — the caller falls back to the always-correct
    combinational emit rather than shipping unverified pipelined RTL.
    """
    import shutil as _sh
    import subprocess as _sp
    import tempfile
    wi = result.get("wrapper_in") or []
    wo = result.get("wrapper_out") or []
    if not wi or not wo:
        print(f"[alkaid_worker] {module}: no wrapper layout for RTL A/B",
              file=sys.stderr, flush=True)
        return -1
    if _sh.which("verilator") is None:
        print(f"[alkaid_worker] {module}: verilator not on PATH — cannot "
              f"verify pipelined RTL", file=sys.stderr, flush=True)
        return -1
    top = f"{module}_wrapper"
    # verilator runs from a tempdir -- paths must be absolute or they resolve
    # against it (the silent all-quarantine failure mode when callers pass a
    # relative out_dir)
    src = (rtl_dir / "src").resolve()
    vfiles = sorted(str(p) for p in src.glob("*.v")) + \
        sorted(str(p) for p in (src / "static").glob("*.v"))
    try:
        with tempfile.TemporaryDirectory(prefix="rtl_ab_") as td:
            tdp = Path(td)
            (tdp / "sim_main.cpp").write_text(_AB_SIM.replace("%TOP%", top))
            (tdp / "whatever.mem").write_text("0\n")
            if (src / "memfiles").exists():
                _sh.copytree(src / "memfiles", tdp / "memfiles")
            r = _sp.run(["verilator", "-Wno-fatal", "--cc", *vfiles,
                         "--top-module", top, "--exe", "sim_main.cpp",
                         "--Mdir", str(tdp / "obj")],
                        cwd=tdp, capture_output=True, text=True, timeout=600)
            if r.returncode:
                print(f"[alkaid_worker] {module}: RTL A/B verilate failed: "
                      + " | ".join(r.stderr[-1500:].splitlines()),
                      file=sys.stderr, flush=True)
                return -1
            m = _sp.run(["make", "-C", str(tdp / "obj"), "-f", f"V{top}.mk",
                         "-j4"], capture_output=True, text=True, timeout=600)
            if m.returncode:
                print(f"[alkaid_worker] {module}: RTL A/B build failed: "
                      + " | ".join(m.stderr[-1500:].splitlines()),
                      file=sys.stderr, flush=True)
                return -1
            ns = xs.shape[0]
            lines = [f"{ns} {len(wi)} {len(wo)} {stages + 3}"]
            lines.append(" ".join(f"{e['low']} {e['high'] - e['low'] + 1}"
                                  for e in wi))
            lines.append(" ".join(f"{e['low']} {e['high'] - e['low'] + 1}"
                                  for e in wo))
            for i in range(ns):
                codes = []
                for e in wi:
                    w = e["high"] - e["low"] + 1
                    raw = int(round(xs[i, e["buf_idx"]] / e["step"]))
                    codes.append(str(raw & ((1 << w) - 1)))
                lines.append(" ".join(codes))
            run = _sp.run([str(tdp / "obj" / f"V{top}")],
                          input="\n".join(lines) + "\n", cwd=tdp,
                          capture_output=True, text=True, timeout=600)
            if run.returncode:
                print(f"[alkaid_worker] {module}: RTL A/B sim failed: "
                      + " | ".join(run.stderr[-1500:].splitlines()),
                      file=sys.stderr, flush=True)
                return -1
            bad = 0
            got_rows = run.stdout.strip().splitlines()
            for i in range(ns):
                got = list(map(int, got_rows[i].split()))
                for k, e in enumerate(wo):
                    w = e["high"] - e["low"] + 1
                    exp = int(round(want[i, e["out_idx"]] / e["step"])) \
                        & ((1 << w) - 1)
                    if got[k] != exp:
                        bad += 1
            return bad
    except Exception as exc:                     # any infra failure -> fallback
        print(f"[alkaid_worker] {module}: RTL A/B errored: {exc!r}",
              file=sys.stderr, flush=True)
        return -1


def main() -> int:
    """Read the JSON payload on stdin, run it, write the JSON result on stdout."""
    payload = json.load(sys.stdin)
    # Alkaid's codegen classes print progress banners to stdout; our stdout
    # is the JSON protocol channel, so run everything with stdout -> stderr
    # and emit the JSON result at the very end.
    with contextlib.redirect_stdout(sys.stderr):
        result = _run(payload)
    json.dump(result, sys.stdout)
    return 0


def _run(payload: dict) -> dict:
    """Build, optimise, cost, optionally execute + emit — return the metrics dict."""
    comb = build_comb(payload["spec"])

    # Optimise the spliced CombLogic with Alkaid's OWN pass pipeline before
    # costing/emit — the same passes `alkaid convert` runs on its designs:
    # canonicalisation + const-propagation, dead-code elimination, common-
    # subexpression elimination, null-quant elimination, and the affine-
    # interval retrace that tightens datapath bitwidths, then the surrogate
    # cost model. These are semantics-preserving (bit-exactness verified),
    # and skipping them was the entire source of the LUT gap to Alkaid
    # (170,578 -> 128,051 on JEDI-linear p8x3f, i.e. 1.31x -> ~1.0x).
    # optimize() includes add_surrogate; the flag lets callers request the
    # un-optimised (add_surrogate-only) design for ablation.
    if payload.get("optimize", True):
        from alkaid.trace.passes import optimize as _optimize
        comb = _optimize(comb)
    else:
        from alkaid.trace.passes.surrogate import add_surrogate
        comb = add_surrogate(comb)
    lat = comb.latency
    # Per-IO qints of the FINAL (optimized) comb: RTL ports carry raw values
    # in these retraced step units, NOT in the declared qint's 2^-frac —
    # cross-kernel composition (e.g. the folded SumPool boundary) must align
    # scales from here, so report them. Inputs are READ ops in buf order.
    reads = sorted((op.id0, i) for i, op in enumerate(comb.ops)
                   if op.opcode == -1)
    result: dict = {
        "n_ops": len(comb.ops),
        "n_tables": len(comb.lookup_tables or ()),
        "luts": float(comb.cost),
        "comb_delay_ns": float(max(lat) if hasattr(lat, "__iter__") else lat),
        "in_qints": [[float(comb.ops[i].qint.min), float(comb.ops[i].qint.max),
                      float(comb.ops[i].qint.step)] for _, i in reads],
        "out_qints": [[float(comb.ops[oi].qint.min), float(comb.ops[oi].qint.max),
                       float(comb.ops[oi].qint.step)] for oi in comb.out_idxs],
        "out_shifts": [int(s) for s in comb.out_shifts],
        "out_negs": [bool(b) for b in comb.out_negs],
        "inp_shifts": [int(s) for s in comb.inp_shifts],
    }

    # Wrapper I/O layout: the emitted *_wrapper presents each input/output at a
    # FIXED external model_inp/model_out bit range (Alkaid's hetero_io_map),
    # inputs in comb order (= the spec's read-op order, so recoverable to the
    # caller's buf_idx). A composing fold wrapper drives inputs by ROLE (per-lane
    # vs broadcast) using this map, and reads every output feature — including
    # affine-constant ones the inner module drops. Only value bits matter (pads
    # are don't-care on input, constant on output).
    try:
        from alkaid.codegen.rtl.verilog.io_wrapper import hetero_io_map
        from alkaid.types import minimal_kif as _mkif
        reg_in, _hi, _pi, shp_in = hetero_io_map(comb.inp_qint, merge=False)
        # inp_qint is BUFFER-indexed (nominal length; qints[op.id0]), and
        # hetero_io_map masks kif-0 entries from `regular` in place — so slot k
        # belongs to the k-th SURVIVING nominal buffer index. buf_idx is that
        # nominal index directly (indexing the spec read-op list with it, as an
        # earlier revision did, mixes op-order with buffer-order semantics).
        in_surv = [i for i, q in enumerate(comb.inp_qint) if sum(_mkif(q)) > 0]
        result["wrapper_in_width"] = int(shp_in[0])
        result["wrapper_in"] = [
            {"buf_idx": int(in_surv[k]),
             "high": int(hi), "low": int(lo),
             "step": float(comb.inp_qint[in_surv[k]].step)}
            for k, (hi, lo) in enumerate(reg_in)]
        reg_out, _ho, _po, shp_out = hetero_io_map(comb.out_qint, merge=False)
        out_surv = [i for i, q in enumerate(comb.out_qint) if sum(_mkif(q)) > 0]
        result["wrapper_out_width"] = int(shp_out[0])
        result["wrapper_out"] = [
            {"out_idx": int(out_surv[k]), "high": int(hi), "low": int(lo),
             "step": float(comb.out_qint[out_surv[k]].step),
             "shift": int(comb.out_shifts[out_surv[k]])}
            for k, (hi, lo) in enumerate(reg_out)]
    except Exception as _e:   # metadata is best-effort; never fail the emit
        result["wrapper_layout_error"] = repr(_e)

    if payload.get("inputs") is not None:
        out = comb(np.asarray(payload["inputs"], dtype=np.float64))
        result["outputs"] = np.asarray(out, dtype=np.float64).tolist()

    if payload["mode"] == "emit":
        out_dir = Path(payload["out_dir"])
        module = payload.get("module_name", "graphite_kernel")
        flavors = payload.get("flavors", ["verilog"])
        result["out_dir"] = str(out_dir)

        if "verilog" in flavors:
            from alkaid.codegen.rtl import RTLModel

            rtl_dir = out_dir / "rtl"
            # Clock period must track the pipeliner's per-stage delay target:
            # RTLModel defaults clock_period=5 ns regardless of latency_cutoff,
            # which mis-constrains the XDC/SDC for every other cutoff.
            _lat = payload.get("latency_cutoff", -1)
            _clk = payload.get("clock_period") or (_lat if _lat > 0 else 5)
            model = RTLModel(
                comb, rtl_dir, prj_name=module, flavor="verilog",
                latency_cutoff=_lat,
                clock_period=_clk,
                print_latency=False,
            )
            # Pipeline-transform A/B quarantine: Alkaid's pipeline transform
            # can MIS-COMPUTE some kernels (measured: JEDI fused emb0+emb1,
            # 22/64 outputs wrong in steady state; the CNN kernels are fine) —
            # same doctrine as the optimize() wrap quarantine: verify the
            # stage cascade against the comb reference on grid samples and
            # fall back to a combinational emit for this kernel on mismatch.
            # Never a silently-wrong kernel.
            _pipe = getattr(model, "_pipe", None)
            if _lat > 0 and _pipe is not None:
                _rng = np.random.default_rng(20260814)
                _ns = 16
                _cols = []
                for _q in comb.inp_qint:
                    _n = max(int(round((_q.max - _q.min) / _q.step)), 0)
                    _cols.append(_q.min + _q.step *
                                 _rng.integers(0, _n + 1, size=_ns))
                _xs = np.stack(_cols, axis=1).astype(np.float64)
                # CombLogic.__call__ is the per-sample reference interpreter
                _want = np.asarray([comb(_xs[i]) for i in range(_ns)],
                                   dtype=np.float64)
                _got = np.asarray([_pipe(_xs[i]) for i in range(_ns)],
                                  dtype=np.float64)
                if not np.array_equal(_want, _got):
                    _bad = int(np.any(_want != _got, axis=0).sum())
                    print(f"[alkaid_worker] {module}: pipeline transform "
                          f"mis-computes {_bad}/{_want.shape[1]} outputs vs "
                          f"the comb reference — falling back to COMBINATIONAL "
                          f"emit for this kernel (upstream Alkaid bug)",
                          file=sys.stderr, flush=True)
                    result["pipeline_fallback"] = _bad
                    _pipe = None
                    model = RTLModel(
                        comb, rtl_dir, prj_name=module, flavor="verilog",
                        latency_cutoff=-1, print_latency=False,
                    )
            model.write(metadata={"luts": result["luts"],
                                  "comb_delay_ns": result["comb_delay_ns"]})
            # RTL-level A/B quarantine: the pipeline transform can be
            # value-correct in the reference interpreter while the emitted
            # STAGE RTL mis-computes (measured: JEDI pass2c0/pass2c2, 22/21
            # stages, wrong in steady state; shallow kernels fine — an
            # upstream stage-codegen bug the python A/B cannot see). Verilate
            # the emitted wrapper on the same samples; on mismatch fall back
            # to a combinational re-emit. Never a silently-wrong kernel.
            if _lat > 0 and _pipe is not None and "pipeline_fallback" not in result:
                _nbad = _rtl_ab_check(rtl_dir, module, result, _xs, _want,
                                      int(result_meta_latency(rtl_dir)))
                if _nbad:
                    _why = (f"mis-computes {_nbad} output slot value(s) vs the "
                            f"comb reference (transform was correct in python; "
                            f"upstream Alkaid stage-codegen bug)"
                            if _nbad > 0 else
                            "could not be verified (A/B infrastructure failure "
                            "above)")
                    print(f"[alkaid_worker] {module}: emitted PIPELINED RTL "
                          f"{_why} — falling back to COMBINATIONAL emit for "
                          f"this kernel", file=sys.stderr, flush=True)
                    result["pipeline_fallback_rtl"] = _nbad
                    for _sf in (rtl_dir / "src").glob(f"{module}_stage*.v"):
                        _sf.unlink()
                    model = RTLModel(
                        comb, rtl_dir, prj_name=module, flavor="verilog",
                        latency_cutoff=-1, print_latency=False,
                    )
                    model.write(metadata={"luts": result["luts"],
                                          "comb_delay_ns": result["comb_delay_ns"]})
            # Surface the pipeliner's outcome to the caller: stage count and
            # register spend live only in the written rtl/metadata.json.
            try:
                _meta = json.loads((rtl_dir / "metadata.json").read_text())
                result["latency"] = _meta.get("latency")
                result["reg_bits"] = _meta.get("reg_bits")
            except Exception:
                result["latency"] = result["reg_bits"] = None
            vfiles = sorted(str(p.relative_to(rtl_dir))
                            for p in rtl_dir.rglob("*.v"))
            result["verilog_files"] = vfiles
            result["verilog_lines"] = sum(
                len((rtl_dir / f).read_text().splitlines()) for f in vfiles)

        if "vitis" in flavors:
            from alkaid.codegen.hls import HLSModel

            hls_dir = out_dir / "hls"
            hmodel = HLSModel(comb, hls_dir, prj_name=module, flavor="vitis",
                              print_latency=False)
            hmodel.write(metadata={"luts": result["luts"],
                                   "comb_delay_ns": result["comb_delay_ns"]})
            cfiles = sorted(str(p.relative_to(hls_dir))
                            for p in hls_dir.rglob("*.cc"))
            cfiles += sorted(str(p.relative_to(hls_dir))
                             for p in hls_dir.rglob("*.hh"))
            cfiles += sorted(str(p.relative_to(hls_dir))
                             for p in hls_dir.rglob("*.cpp"))
            cfiles += sorted(str(p.relative_to(hls_dir))
                             for p in hls_dir.rglob("*.h"))
            result["hls_files"] = cfiles
            result["hls_lines"] = sum(
                len((hls_dir / f).read_text().splitlines()) for f in cfiles)

    return result


if __name__ == "__main__":
    sys.exit(main())
