"""The GRAPHITE EMITTER — a whole FOLDED network as one self-contained `.v`,
graph-driven (no hardcoded layer names or pass structure).

Division of labour (the project thesis — Alkaid owns the kernel, Graphite owns
time): the per-lane processing-element kernels are emitted by **Alkaid's
emitter** (Alkaid's `RTLModel`, DA/CMVM-optimised, real constants + widths),
reached through the `arch_to_alkaid` bridge. THIS module is the **Graphite
emitter**: the Graphite-authored folded structural RTL that instances P of those
Alkaid kernels and runs them over T cycles — the mod-T FSM, holding registers,
muxing, fold-boundary accumulator (`fold_emit.py`), the per-feature edge-quant
wiring and lossless requant glue, the broadcast-add interaction, and the
graph-driven assembly (`fold_regions.py`) + multi-pass top module built here.

The assembly is derived from the fold-annotated Op-IR graph (folding is Op-IR's
optimization — `optimisation.plan.annotate_folds`) via `fold_regions.segment`, which
yields fold passes (lane chains + interactions + a reduction each) and global
chains (requant-fed unfolded runs, broadcast or output). Any model in the
extraction vocabulary (input/embedding/dense/sumpool/add) emits through this
one path; JEDI-linear p8x3f is the regression-anchored instance:

  input -> emb0 (fold-reduce) -> pool0 -> requant -> dense2 -> global
        -> [emb0+emb1 -> +global -> emb3] (fold-reduce) -> pool1
        -> requant -> dense4->7 (tail) -> out[5]

Per-feature edge quantizers live INSIDE the Alkaid kernels (via the
`<consumer>__iqkif<j>` convention — the bit-exactness fix, generalized); the
requant glue between kernels stays lossless.
`emit_folded_network` returns the combined Verilog + the metadata a simulator
needs; with `out_dir` it also writes the self-contained `folded_jedi_p{P}.v`.
Used by `emit_rtl.py --fold`, `verify_fold_network.py`, and
`verify_fold_network_keras.py` (single source of truth for the assembly).

Env: a library imported by the `heterograph`-env folded-emit scripts; it drives
Alkaid's emitter (the `~/.venvs/alkaid` bridge) for the per-lane kernels.
"""
from __future__ import annotations

import math
from pathlib import Path

from ir.graph_import import build_nn_ir_from_graph
from lower.nn_to_op import LOWER_NN_TO_OP
from lower.op_to_arch import LOWER_OP_TO_ARCH
from optimisation.plan import annotate_folds
from optimisation.lane import build_chain_kernel, io_slices, parse_model_ports
from optimisation.bind import ControlFSM, LaneAssignment, _lane_slots, _sel_bits
from optimisation.emit import AddField, FieldSpec, emit_bcast_add, emit_folded_reduce
from optimisation.regions import Interaction, LaneChain, segment

TOP = "folded_jedi"
_frac = lambda q: int(round(-math.log2(q[2])))
_sgn = lambda q: q[0] < 0


def _ofrac(kern, f):
    """Effective output frac of kernel feature `f`.

    An Alkaid RTL kernel drives each `model_out` field with the RAW op value in
    the op's (retraced) step units — the wrapper only re-slices/sign-extends, it
    does NOT apply the op's `out_shift`. The TRUE value the field represents is
    `raw * step * 2**out_shift`, i.e. frac = `_frac(out_q) - out_shift`. The glue
    (inter-kernel adds, requant) and the final decode must read every kernel
    output at THIS frac. With `optimize=False` Alkaid does not retrace, so every
    `out_shift` is 0 and this reduces to `_frac(out_q)` (baseline stays exact);
    with `optimize=True` the retrace redistributes the same integer value into a
    coarse step + a nonzero shift, and dropping the shift blows the scale up by
    `2**|out_shift|`."""
    return _frac(kern["out_q"][f]) - int(kern["out_sh"][f])
# wide, non-rounding input grid for a kernel doing its own per-feature input
# Quantize: the glue delivers the exact value; the ALIR Quantize does the
# rounding. Frac 18 > every producer edge frac; int 24 > any accumulator sum.
WIDE = {"signed": True, "int_bits": 24, "frac_bits": 18}


def _widen_inport(kern, nf, wide):
    """Override in_sl/in_q for a kernel built with a wide per-feature input
    Quantize. Alkaid drops UNREAD (pruned) input features from the emitted read
    list, so `io_slices` returns < nf entries — but the port is still nf uniform
    `wide`-width slots (feature f at [f*w +: w]). The glue must address all nf by
    layout, delivering every feature (pruned ones are ignored by the kernel)."""
    w = kern["ib"] // nf
    assert kern["ib"] == w * nf, f"port {kern['ib']} not {nf}x uniform"
    kern["in_sl"] = [(f * w, w) for f in range(nf)]
    kern["in_q"] = [(-1.0, 1.0, 2.0 ** (-wide["frac_bits"]))] * nf   # sign+step read
    return kern


def _zero_bit(survivor_slices, ob):
    """Lowest bit of a wrapper out port covered by NO survivor slot. The wrapper
    zero-fills every bit it does not drive, so this bit is a constant 0 — the
    read target for pruned (affine-constant-ZERO) features."""
    bit = 0
    for lo, w in sorted(survivor_slices):
        if bit < lo:
            return bit
        bit = max(bit, lo + w)
    assert bit < ob, "wrapper port has no zero bit (nothing pruned?)"
    return bit


def _emit_kernel(em, work, g_op, name, *, optimize=False, cmvm=False,
                 latency_cutoff: float = -1):
    """Lower `g_op` to Arch-IR, emit it via Alkaid's emitter, and return the
    kernel record — files, model_inp/out bit widths + per-feature slices, and
    the in/out qints/shifts read back from the emitted Verilog.

    `latency_cutoff > 0` pipelines the kernel. The record's `latency` is the
    TRUE input->output depth in cycles: Alkaid's metadata counts STAGES, and
    the emitted top adds a registered model_out on top of the per-stage input
    registers (input during cycle c -> output during c + stages + 1; measured,
    see network_op._emit_kernel). Pipelined kernels are always instanced via
    their `{name}_wrapper` (pure assigns, fixed layout): the inner pipelined
    top drives model_out from an always block, so `io_slices`' assign regex
    reads nothing there."""
    ga = LOWER_OP_TO_ARCH.run(g_op)
    res = em.emit(ga, work / name, name, flavors=("verilog",),
                  optimize=optimize, cmvm=cmvm, latency_cutoff=latency_cutoff)
    lat = (int(res["latency"]) + 1) if res.get("latency") else 0
    src = work / name / "rtl" / "src"
    text = (src / f"{name}.v").read_text()
    files = sorted(src.glob("*.v")) + sorted((src / "static").glob("*.v"))
    if not optimize and lat == 0:
        ib, ob = parse_model_ports(text)
        in_sl = io_slices(text, "model_inp")
        return {"files": files, "mod": name, "ib": ib, "ob": ob,
                "in_sl": in_sl, "in_map": list(range(len(in_sl))),
                "out_sl": io_slices(text, "model_out"), "in_q": res["in_qints"],
                "out_q": res["out_qints"], "out_sh": res["out_shifts"],
                "latency": 0,
                "luts": float(res.get("luts") or 0.0),
                "comb_delay_ns": float(res.get("comb_delay_ns") or 0.0),
                "reg_bits": int(res.get("reg_bits") or 0)}
    # optimize=True (DA-optimized kernel): the inner module PRUNES
    # affine-constant features and repacks the survivors, so its ports are NOT
    # feature-aligned. Instance the emitted *_wrapper* instead — it presents the
    # FIXED external layout (hetero_io_map; identical across optimize) and
    # zero-fills pruned outputs (they are affine-constant ZERO: their retraced
    # qint is min=max=0). Per-feature slices come from the worker's wrapper_out
    # map (out_idx = original feature index); pruned features read a wrapper
    # zero-fill bit and carry a trivial (0, frac 0) grid, so every downstream
    # add/requant sees the true value 0 on a valid grid.
    wtext = (src / f"{name}_wrapper.v").read_text()
    ib, ob = parse_model_ports(wtext)
    nf = len(res["out_qints"])
    wo = res.get("wrapper_out")
    assert wo is not None, \
        f"{name}: no wrapper layout ({res.get('wrapper_layout_error')})"
    by_f = {e["out_idx"]: e for e in wo}
    zbit = (_zero_bit([(e["low"], e["high"] - e["low"] + 1) for e in wo], ob)
            if len(by_f) < nf else 0)
    out_sl, out_q = [], []
    for f in range(nf):
        e = by_f.get(f)
        if e is not None:
            out_sl.append((e["low"], e["high"] - e["low"] + 1))
            out_q.append(tuple(res["out_qints"][f]))
        else:                                       # pruned: constant zero
            out_sl.append((zbit, 1))
            out_q.append((0.0, 1.0, 1.0))           # unsigned, frac 0
    wi = sorted(res.get("wrapper_in") or [], key=lambda e: e["low"])
    in_sl = [(e["low"], e["high"] - e["low"] + 1) for e in wi]
    assert len(in_sl) == len(res["in_qints"]), \
        f"{name}: wrapper/read count mismatch ({len(in_sl)}/{len(res['in_qints'])})"
    # DA may PRUNE hard-pruned inputs (kif-0, value always 0 — e.g. p16x16f's 26
    # pruned input features): in_sl/in_q then cover the SURVIVORS only, in buf
    # order. in_map carries each slot's NOMINAL input index (the worker's
    # buf_idx) so hosts can pack a nominal-length row into surviving slots;
    # pruned features contribute nothing (their constant 0 is baked in).
    in_map = [int(e["buf_idx"]) for e in wi]
    assert in_map == sorted(in_map), \
        f"{name}: wrapper input slots not in buf order — in_q pairing invalid"
    return {"files": files, "mod": f"{name}_wrapper", "ib": ib, "ob": ob,
            "in_sl": in_sl, "in_q": res["in_qints"], "in_map": in_map,
            "out_sl": out_sl, "out_q": out_q, "out_sh": res["out_shifts"],
            "latency": lat,
            "luts": float(res.get("luts") or 0.0),
            "comb_delay_ns": float(res.get("comb_delay_ns") or 0.0),
            "reg_bits": int(res.get("reg_bits") or 0)}


def _requant(name, src_fields, dst_kernel):
    """Per-feature requant a->z (b tied to 0): from src accumulator grid to the
    dst kernel's (wide, lossless) input grid. src_fields = [(width, frac,
    signed)] per feature."""
    fields, ao, bo, zo = [], 0, 0, 0
    for f, (aw, af, asg) in enumerate(src_fields):
        zw = dst_kernel["in_sl"][f][1]; zf = _frac(dst_kernel["in_q"][f]); zsg = _sgn(dst_kernel["in_q"][f])
        fields.append(AddField(ao, aw, af, asg, bo, 1, 0, False, zo, zw, zf, zsg))
        ao += aw; bo += 1; zo += zw
    return emit_bcast_add(name, fields), ao, bo, zo


def emit_folded_network(spec, kernels, P, em, work, out_dir=None, *,
                        optimize=False, cmvm=False, neurons_per_step=None,
                        latency_cutoff: float = -1, factor: int | None = None):
    """Emit the whole folded network at `P` LANES, graph-driven.

    ⚠️ `P` is lanes, NOT the op-net emitter's fold `factor` — they are inverse.
    `T = ceil(N/P)`, so `P=N` is spatial and `P=1` is maximum fold, whereas
    `emit_folded_opnet(factor=...)` derives `P = ceil(N/factor)`, so `factor=1`
    is spatial. Passing a fold factor into this `P` slot silently emits the
    opposite corner of the design space. Callers that hold a fold factor should
    pass `factor=` instead and leave `P=None`; N is only known here, after
    segmentation.

    `spec`/`kernels` are the extracted graph (already `fold_pool_scales`'d by
    the caller — note it RETURNS adjusted copies rather than mutating).
    `work` is a scratch dir for the per-lane Alkaid kernel emits.
    Returns a dict with the combined Verilog (`verilog`), `top` module name,
    and the metadata a simulator needs. If `out_dir` is given, writes
    `folded_jedi_p{P}.v` there.

    `optimize=True` runs Alkaid's DA optimization (`optimize()`) on every
    kernel — multiplierless shift-add datapaths (measured: 80 -> 0 MULT18X18D
    per lane) — and assembles via the kernels' *_wrapper* modules (fixed
    feature-aligned external layout; pruned features zero-filled).
    `cmvm=True` additionally enables the explicit CMVM/da4ml pass.

    `latency_cutoff > 0` pipelines each pass's PER-LANE kernels (Alkaid
    latency-cutoff): an interaction lane composes to a pipeline of depth
    sum(chain latencies) (the broadcast adds are combinational and the
    broadcast operand is stable for the whole run), and the pass's folded
    reduce runs the latency-aware T+L schedule. GLOBAL chains (dense2, the
    output tail — combinational instances between passes, no done of their
    own) always emit combinational: their inputs settle at a pass's done
    edge and are consumed the next cycle."""
    work = Path(work)

    # ---- 1. graph -> fold annotation -> plan (no layer names from here on) --
    g_nn, name_of = build_nn_ir_from_graph(spec, kernels)
    g_op = LOWER_NN_TO_OP.run(g_nn)
    g = annotate_folds(g_op, factor=1)          # pass structure is factor-independent
    # output-neuron tiling (--fold-neurons Q): annotate the unfolded dense tail
    # in the `neuron_fold` namespace (validated). NOTE: the tiled-tail SPLICE
    # (emit_folded_dense_chain in place of the fused output kernel) is the next
    # step — the chain emitter is built + verified standalone (fold_dense.py),
    # the whole-network splice + bit-exact-to-Keras gate is pending. Until then
    # the annotation is recorded but the emitted tail stays fused (un-tiled), so
    # the flag never yields a silently-wrong network.
    neuron_fold = None
    if neurons_per_step is not None:
        from optimisation.plan import NEURON_FOLD_NS, annotate_neuron_folds
        annotate_neuron_folds(g, neurons_per_step=neurons_per_step)
        tiled = [v for v in g.vertices if g.pmap[v].get(NEURON_FOLD_NS)]
        neuron_fold = {"Q": neurons_per_step, "tiled_dense_vertices": len(tiled),
                       "splice": "pending"}
    plan = segment(g, name_of, spec, kernels)
    assert plan.passes, "no fold passes found — nothing to fold"
    Ns = {p.N for p in plan.passes}
    assert len(Ns) == 1, f"v1 supports one lane extent across passes, got {Ns}"
    N = Ns.pop()
    if factor is not None:
        if P is not None:
            raise ValueError("emit_folded_network: pass either P (lanes) or "
                             f"factor (steps), not both (got P={P}, factor={factor})")
        P = math.ceil(N / max(1, min(int(factor), N)))   # same law as plan._npt
    if P is None:
        raise ValueError("emit_folded_network: need P (lanes) or factor (steps)")
    T = math.ceil(N / P)

    def K(ref):
        """Resolve a (consumer, j) edge-quant reference to its iqkif array."""
        return kernels[f"{ref[0]}__iqkif{ref[1]}"] if ref else None

    # ---- 2. emit every kernel in the plan -----------------------------------
    def build_chain(name, layers, *, out_q=None, in_q=None, cutoff=-1.0):
        """Build + emit a single-lane chain kernel for `layers` (with optional
        wide input edge-quant and output edge-quant); return its kernel record."""
        gk, _ = build_chain_kernel(
            spec, kernels, layers, layers[1:],
            out_quant_kif=K(out_q),
            in_quant_kif=K(in_q), in_wide_qint=WIDE if in_q else None)
        kern = _emit_kernel(em, work, gk, name, optimize=optimize, cmvm=cmvm,
                            latency_cutoff=cutoff)
        if in_q is not None:
            # wide-input kernel: address the port by layout (Alkaid drops the
            # reads of pruned features); feature count from the kif array
            import numpy as np
            arr = np.asarray(K(in_q))
            sub = arr[:, 0, :] if arr.ndim == 3 else arr
            kern = _widen_inport(kern, sub.shape[-1], WIDE)
        return kern

    chain_kern: dict[int, dict] = {}            # id(step) -> kernel record
    for p in plan.passes:
        for i, s in enumerate(p.steps):
            if isinstance(s, LaneChain):
                chain_kern[id(s)] = build_chain(
                    f"{p.id}c{i}", s.layers, out_q=s.out_quant, in_q=s.in_quant,
                    cutoff=latency_cutoff)
    glob_kern: dict[str, dict] = {}
    for c in plan.globals_:
        # globals are combinational instances between passes — never pipelined
        glob_kern[c.id] = build_chain(
            f"k{c.id}", c.layers, out_q=c.out_quant, in_q=c.in_quant)
        assert glob_kern[c.id]["latency"] == 0, \
            f"global chain {c.id} emitted with latency {glob_kern[c.id]['latency']}"

    # ---- 3. per-pass folded reduce (+ multi-stage interaction lane) ---------
    XWs = {chain_kern[id(p.steps[0])]["ib"] for p in plan.passes
           if isinstance(p.steps[0], LaneChain)}
    assert len(XWs) == 1, f"v1: all passes read the same network input, got {XWs}"
    XW = XWs.pop()

    parts_glue: list[str] = []
    pass_hw: dict[str, dict] = {}               # pass id -> {fields, acc_bits, bcast, module}

    def reduce_v(name, in_bits, out_bits, fields, kmod, kin, kout, bcast=0,
                 klat=0):
        """Verilog for one pass's fold-P folded reduce over the lane kernel `kmod`."""
        la = LaneAssignment("r", 0, "MatMul", P, T, N, _lane_slots(N, P, T), P * T - N)
        fsm = ControlFSM(0, T, _sel_bits(T), ("r",), {"r": tuple(range(T))})
        return emit_folded_reduce(la, fsm, in_bits=in_bits, out_bits=out_bits, fields=fields,
                                  kernel_module=kmod, kernel_in_port=kin, kernel_out_port=kout,
                                  bcast_bits=bcast, kernel_latency=klat,
                                  name=name).verilog

    for p in plan.passes:
        last = chain_kern[id(p.steps[-1])]
        AB = max(w for _, w in last["out_sl"]) + int(math.ceil(math.log2(N)))
        fields = [FieldSpec(o, w, _sgn(last["out_q"][f]), AB)
                  for f, (o, w) in enumerate(last["out_sl"])]
        interactions = [s for s in p.steps if isinstance(s, Interaction)]
        # a lane composed of pipelined chain kernels is itself a pipeline of
        # depth sum(chain latencies): the broadcast adds between them are
        # combinational and the broadcast operand (a global) is stable for
        # the whole run, so values stream through unchanged.
        lane_lat = sum(chain_kern[id(s)]["latency"]
                       for s in p.steps if isinstance(s, LaneChain))
        if not interactions:
            kmod, kin, kout = chain_kern[id(p.steps[0])]["mod"], "model_inp", "model_out"
            bcast = 0
        else:
            # Compose the lane module: C0 -> add(g0) -> C1 -> add(g1) -> ...
            # pin = {globals (high, in interaction order) | x (low XW bits)}
            bcast = sum(glob_kern[s.global_chain]["ob"] for s in interactions)
            clk_port = "input wire clk, " if lane_lat else ""
            lines = [f"module {p.id}_lane ({clk_port}"
                     f"input wire [{XW + bcast - 1}:0] pin, "
                     f"output wire [{last['ob'] - 1}:0] model_out);"]
            lines.append(f" wire [{XW - 1}:0] x = pin[{XW - 1}:0];")
            goff = XW
            for n_i, s in enumerate(interactions):
                gw = glob_kern[s.global_chain]["ob"]
                lines.append(f" wire [{gw - 1}:0] gl{n_i} = pin[{goff + gw - 1}:{goff}];")
                goff += gw
            prev_sig, n_i = "x", 0
            for i, s in enumerate(p.steps):
                if isinstance(s, LaneChain):
                    kk = chain_kern[id(s)]
                    sig = f"w{i}"
                    kclk = ".clk(clk), " if kk["latency"] else ""
                    lines.append(f" wire [{kk['ob'] - 1}:0] {sig};")
                    lines.append(f" {kk['mod']} u{i} ({kclk}.model_inp({prev_sig}), .model_out({sig}));")
                    prev_sig = sig
                else:
                    # broadcast-add: prev chain out (+ global) -> next chain's wide in
                    nxt = chain_kern[id(p.steps[i + 1])]
                    gk = glob_kern[s.global_chain]
                    pk = chain_kern[id(p.steps[i - 1])]
                    ia_fields = []
                    for f in range(len(nxt["in_sl"])):
                        # a=prev chain out, b=global out: both kernel OUTPUTS, so
                        # read at the effective (shift-aware) frac. z=next kernel
                        # INPUT (no shift — inp_shifts are always 0).
                        # Address a/b/z by each operand's ACTUAL packed slice
                        # offset (out_sl/in_sl), NOT a dense running counter: with
                        # optimize=True the operands are *_wrapper* words whose
                        # feature slices are non-contiguous (pruned zero-fill +
                        # sign-extension bits between features). With optimize=False
                        # the layout is dense, so the slice offset equals the old
                        # running offset — baseline unchanged.
                        ao, bo, zo = (pk["out_sl"][f][0], gk["out_sl"][f][0],
                                      nxt["in_sl"][f][0])
                        ia_fields.append(AddField(
                            ao, pk["out_sl"][f][1], _ofrac(pk, f), _sgn(pk["out_q"][f]),
                            bo, gk["out_sl"][f][1], _ofrac(gk, f), _sgn(gk["out_q"][f]),
                            zo, nxt["in_sl"][f][1], _frac(nxt["in_q"][f]), _sgn(nxt["in_q"][f])))
                    parts_glue.append(emit_bcast_add(f"{p.id}_iadd{n_i}", ia_fields))
                    sig = f"a{i}"
                    lines.append(f" wire [{nxt['ib'] - 1}:0] {sig};")
                    lines.append(f" {p.id}_iadd{n_i} ui{n_i} (.a_in({prev_sig}), "
                                 f".b_in(gl{n_i}), .z_out({sig}));")
                    prev_sig = sig
                    n_i += 1
            lines.append(f" assign model_out = {prev_sig};")
            lines.append("endmodule")
            parts_glue.append("\n".join(lines) + "\n")
            kmod, kin, kout = f"{p.id}_lane", "pin", "model_out"
        parts_glue.append(reduce_v(f"{p.id}_red", XW, last["ob"], fields,
                                   kmod, kin, kout, bcast=bcast, klat=lane_lat))
        pass_hw[p.id] = {"fields": fields, "acc_bits": sum(f.acc_bits for f in fields),
                         "bcast": bcast, "last": last, "lane_latency": lane_lat,
                         "interactions": interactions}

    # ---- 4. requants + top ----------------------------------------------------
    out_chain = next(c for c in plan.globals_ if c.role == "output")
    OUT = glob_kern[out_chain.id]

    top_lines = [f"// whole folded network, fold factor P={P} (T={T}); graph-driven",
                 f"// assembly (fold_regions.segment) over real Alkaid DA kernels.",
                 f"module {TOP} ("]
    top_lines.append("  input wire clk, input wire rst,")
    for k, p in enumerate(plan.passes, 1):
        top_lines.append(f"  input wire p{k}_start, input wire [{P * XW - 1}:0] p{k}_x, "
                         f"output wire p{k}_done,")
    top_lines.append(f"  output wire [{OUT['ob'] - 1}:0] y_out")
    top_lines.append(");")

    body: list[str] = []
    for k, p in enumerate(plan.passes, 1):
        hw = pass_hw[p.id]
        acc = f"pool_{p.id}"
        body.append(f"  wire [{hw['acc_bits'] - 1}:0] {acc};")
        conn = [f".clk(clk)", ".rst(rst)", f".start(p{k}_start)", f".x_in(p{k}_x)",
                f".acc_out({acc})", f".done(p{k}_done)"]
        if hw["bcast"]:
            gsigs = "{" + ", ".join(f"y_{s.global_chain}"
                                    for s in reversed(hw["interactions"])) + "}"
            conn.insert(4, f".bcast_in({gsigs})")
        body.append(f"  {p.id}_red u_{p.id} ({', '.join(conn)});")
        # globals sourced from this pass
        for c in plan.globals_:
            if c.source_pass != p.id:
                continue
            gk = glob_kern[c.id]
            last = pass_hw[p.id]["last"]
            AB = pass_hw[p.id]["fields"][0].acc_bits
            # the pool accumulator sums RAW kernel outputs (fold_emit sign-
            # extends + adds the raw fields), so it inherits each feature's
            # effective (shift-aware) frac — the shift is uniform across the P
            # instances of the one lane kernel, so it factors out of the sum.
            rq, rq_a, rq_b, rq_z = _requant(
                f"rq_{c.id}",
                [(AB, _ofrac(last, f), _sgn(last["out_q"][f]))
                 for f in range(len(last["out_sl"]))], gk)
            parts_glue.append(rq)
            body.append(f"  wire [{rq_z - 1}:0] in_{c.id}; "
                        f"rq_{c.id} u_rq_{c.id} (.a_in({acc}), .b_in({rq_b}'b0), "
                        f".z_out(in_{c.id}));")
            body.append(f"  wire [{gk['ob'] - 1}:0] y_{c.id}; "
                        f"{gk['mod']} u_{c.id} (.model_inp(in_{c.id}), .model_out(y_{c.id}));")
    body.append(f"  assign y_out = y_{out_chain.id};")
    top = "\n".join(top_lines + body + ["endmodule", ""])

    # ---- 5. assemble (dedup shared static cells by basename) -----------------
    seen, files = set(), []
    for kern in list(chain_kern.values()) + list(glob_kern.values()):
        for f in kern["files"]:
            if f.name in seen:
                continue
            seen.add(f.name); files.append(f)
    verilog = "\n".join(fp.read_text() for fp in files) + "\n" \
        + "\n".join(parts_glue) + "\n" + top

    first = chain_kern[id(plan.passes[0].steps[0])]
    meta = {"verilog": verilog, "top": TOP, "N": N, "P": P, "T": T,
            "optimize": optimize, "cmvm": cmvm,
            "latency_cutoff": latency_cutoff,
            "pass_latency": {p.id: pass_hw[p.id]["lane_latency"]
                             for p in plan.passes},
            "in_lane_bits": XW, "out_bits": OUT["ob"],
            "out_features": plan.out_features,
            "n_passes": len(plan.passes), "plan": plan.describe(),
            "neuron_fold": neuron_fold, "K1": first, "TAIL": OUT}
    if out_dir is not None:
        out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
        vpath = out_dir / f"{TOP}_p{P}.v"
        vpath.write_text(verilog)
        # the (unused, in JEDI) lookup_table cell has $readmemh(MEM_FILE) with
        # default "whatever.mem"; emit a dummy so the design elaborates in yosys
        # (verilator tolerates a missing memfile; yosys errors). No LUT ops here.
        (out_dir / "whatever.mem").write_text("0\n")
        meta["verilog_path"] = str(vpath)
    return meta
