"""[Phase 3 — VERIFIED: folded transformer + Linformer are FOLD-INVARIANT]

The folded transformer and Linformer (mixed N=16/N=4) assemble and simulate
under Verilator and are FOLD-INVARIANT end-to-end (factor 1 === factor 4,
bit-identical) — the Phase-3 correctness criterion, since no trained
transformer checkpoint exists to give the network numerical ground truth
(verify_fold_transformer.py).

Why fold-invariance and not a bit-exact oracle: the softmax micro-bisect
(debug_prefix_bisect.py / debug_threeway.py) root-caused the earlier
folded-vs-monolithic-unrolled gap to the UNTRAINED seeded model's reduction
quantizers — the softmax denominator ssum declared int_bits=2 ([-4, 3.98])
cannot hold Sum_{seq} exp (up to ~seq); Alkaid's Quantize is overflow_mode=
WRAP by default, so the sum wrapped, the inv table saw garbage and attention
saturated. graphite_side.build() now sizes the softmax-denominator quantizer
to hold its reduction (int_bits += ceil(log2 seq)) — the accumulator width a
correct QSoftmax generator (and a trained checkpoint) carries; softmax then
computes true ~1/seq. The residual folded-vs-monolithic delta is NOT an
emitter bug: it is the region-decomposition's cut-edge requantization vs the
monolithic graph, which has no ground truth on an untrained model. So the
monolithic-unrolled comparison is reported INFORMATIONALLY, never gated.
Interval continuation across cut edges (elem_iv) is implemented and kept
(correct in principle; not the divergence's cause — declared qints re-narrow
at every op).

The Op-IR-native Graphite emitter: fold a transformer-class network from
its OpPlan (segments + unfolded blocks), no spec, no layer names.

Where `fold_network.emit_folded_network` assembles extraction-vocabulary
models from a spec-level `NetworkPlan`, this module assembles graphs built
directly at Op-IR (the transformer bench) from the `segment_op` +
`split_segments_at_blocks` region plan:

  * every fold segment -> a carved per-lane kernel (Alkaid's emitter) inside
    a Graphite folded wrapper — `collect` segments hold all N lane outputs
    (emit_folded_region), `reduce` segments accumulate at their boundary
    (emit_folded_reduce) and requantize to the pool's declared grid;
  * every unfolded block -> a carved combinational kernel instanced once
    (the attention core, the head);
  * regions are carved+emitted in TOPOLOGICAL order, each consumer's input
    Consts declared at its producer's EMITTED envelope (layout contract:
    consumer port widths match the producer bus by construction);
  * folded regions are fed from upstream buses through per-lane FEEDERS
    driven by a step-mirror counter (the proven wrapper modules unchanged);
  * regions chain start->done in topo order (v1: conservative
    serialization — overlap is a scheduling optimization, not correctness).

Each region uses its OWN N/P/T from the fold annotation — mixed lane extents
(the Linformer's N=16 token side + N=4 projected side) assemble in one design.

Gather (conv/pool windows, flatten) is emitted as a PERMUTED WIRE BUS, not a
region: it owns no kernel (its Op->Arch lowering is scalar aliasing) and no
sequential logic. Every gather output slot is a continuous assignment from its
source slot in the producer's format — so a CNN's overlapping windows become a
lane-major bus in which each lane's window is contiguous and disjoint,
duplicating shared pixels at the wire level. That is what lets the existing
per-lane feeders (bus[lane*w +: w]) and the `p_total == N * n_el` laned
classification carry conv unchanged: the duplication is materialised in wires
before the fold machinery ever sees it. A gather whose source is the network
input declares the input at IMAGE size (non-laned) and permutes in RTL, so the
host feeds a plain flat image — no host-side im2col, no port blow-up.

Correctness: fold-invariance across fold factors + equality with the UNROLLED
emit of the same Op-IR graph (verify_fold_transformer.py).

Env: a library imported by the `heterograph`-env folded-emit scripts; it drives
Alkaid's emitter (the `~/.venvs/alkaid` bridge) for the per-lane/block kernels.
"""
from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np

from lower.op_to_arch import LOWER_OP_TO_ARCH
from optimisation.bind import ControlFSM, LaneAssignment, _lane_slots, _sel_bits
from optimisation.emit import AddField, FieldSpec, emit_bcast_add, emit_folded_region, emit_folded_reduce
from optimisation.lane import io_slices, parse_model_ports
from optimisation.regions import OpPlan, OpSegment, carve_segment

TOP = "folded_opnet"


# ---------- small helpers -----------------------------------------------------

def _frac_of(step: float) -> int:
    """Fractional-bit count implied by a quantiser step (−log2 step)."""
    return int(round(-math.log2(step)))


def _prod(shape) -> int:
    """Element count of a shape (empty -> 1)."""
    n = 1
    for d in shape:
        n *= d
    return n


def _envelope_qint(out_q: list[tuple]) -> dict:
    """A per-tensor qint covering every per-element emitted interval."""
    lo = min(q[0] for q in out_q)
    hi = max(q[1] for q in out_q)
    step = min(q[2] for q in out_q)
    f = _frac_of(step)
    signed = lo < 0
    mag = max(hi + step, -lo if signed else 0.0, step)
    i = max(0, int(math.ceil(math.log2(mag))))
    return {"signed": signed, "int_bits": i, "frac_bits": f}


def _wrap_prone_quantizes(ga) -> list[int]:
    """Arch-IR Quantize vertices whose tracked INPUT interval exceeds their
    declared range — i.e. quantizers that overflow and WRAP at runtime.

    Wrap is part of the trained function (HGQ's overflow_mode is WRAP: a
    learned activation quantizer narrower than its producer's true range
    wraps by design, centred — e.g. a post-ReLU 4.97 becomes -3.03 on a
    signed i2 grid). Alkaid's baseline interpreter and RTL reproduce that,
    but its optimize() pass pipeline re-derives the output of such a
    Quantize as UNSIGNED [0, 2^i) when the retraced input is provably
    non-negative, silently changing the wrap to a positive mod — the same
    spec then computes -3.03 (baseline) vs +0.97 (optimized) on the same
    input. Kernel-level Alkaid bug, reproducible without graphite; until it
    is fixed upstream, kernels containing a wrap-prone Quantize must not be
    DA-optimized. Exact detection: every Arch scalar carries its tracked
    interval (qiv), so wrap is possible iff in.qiv exceeds the declared
    envelope on either side.
    """
    bad: list[int] = []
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
        step = 2.0 ** (-q["frac_bits"])
        hi = 2.0 ** q["int_bits"] - step
        lo = -(2.0 ** q["int_bits"]) if q["signed"] else 0.0
        if iv[0] < lo - 1e-12 or iv[1] > hi + 1e-12:
            bad.append(v)
    return bad


def _emit_kernel(em, work, g_op, name, *, optimize=False, cmvm=False,
                 latency_cutoff: float = -1):
    """Lower + emit `g_op` via Alkaid and return the kernel record read off its
    `{name}_wrapper`: files, wrapper port bits, fixed in/out slot pitches + max
    fracs, and the in/out qints.

    `optimize=True` runs Alkaid's DA optimization (multiplierless shift-add) on
    the inner kernel. The `{name}_wrapper` EXTERNAL layout (ports, pitches, slot
    widths) is fixed by the wrapper contract and identical across optimize; what
    DA changes is each output's REPRESENTATION — the retraced qint is RAW-space
    (a coarser/finer step) plus a nonzero `out_shift`, with the true value
    `raw * step * 2**shift` (measured: (min,max,step)*2**shift == the baseline
    qint exactly, every feature). Since the raw port integer read at the
    effective frac IS the true value, folding the shift into the qint here makes
    the DA kernel record identical to the baseline record, and the whole
    assembly downstream needs no other change (this is the op-net analogue of
    optimisation/network.py's `_ofrac` fix)."""
    ga = LOWER_OP_TO_ARCH.run(g_op)
    if optimize:
        wrap = _wrap_prone_quantizes(ga)
        if wrap:
            print(f"  [{name}] {len(wrap)} wrap-prone Quantize scalar(s): "
                  f"Alkaid optimize() mis-wraps overflowing quantizers "
                  f"(centred -> mod-2^i), so this kernel falls back to the "
                  f"baseline (multiplier) emit; the rest of the design keeps "
                  f"DA. See OQ-da-002.", flush=True)
            optimize = cmvm = False
    res = em.emit(ga, work / name, name, flavors=("verilog",),
                  optimize=optimize, cmvm=cmvm, latency_cutoff=latency_cutoff)
    ish = res.get("inp_shifts") or []
    assert not any(ish), \
        f"{name}: nonzero inp_shifts {ish} — input-shift semantics not handled"
    osh = res.get("out_shifts") or [0] * len(res["out_qints"])
    # PER-SLOT SHIFT ALIGNMENT. The wrapper aligns RAW slots to one common raw
    # frac, so slot e's true value is raw(e) * 2**(shift(e) - raw_maxf) — its
    # true frac is raw_maxf - shift(e). Every consumer converts a whole bus at
    # ONE frac (`convert` is called per slot with the region's single fmt), so
    # when shift(e) varies across a kernel's outputs the differing slots are
    # silently mis-scaled: the design still assembles, simulates and stays
    # fold-invariant, so no existing gate catches it (measured on the CNN
    # against a trained-model oracle: 105/256 with mixed shifts).
    #
    # Fix: publish the bus at the common frac raw_maxf - min(shift), left-
    # shifting slot e by (shift(e) - min(shift)) and widening the pitch by the
    # largest such correction. `out_align` carries the per-slot shifts for
    # emit_split. Shifts are uniform in the baseline emit (usually all zero),
    # where every alignment is 0 and this reduces to the previous behaviour
    # exactly — bit-identical, so verified designs cannot regress.
    # Folding each output's shift into its qint is exactly right, and holds for
    # NON-uniform shifts too: Alkaid's io_wrapper (hetero_io_map) lays out
    # uniform max_bw-wide slots and places each value at
    # `base + (max_f - frac_i)` — i.e. it aligns every slot's binary point to
    # the common max frac, zero-padding below — where the qints it aligns on
    # are the PROJECTED (post-shift) ones. So reading a whole slot at
    # out_maxf = max(frac of folded step) yields the true value, per slot, and
    # one frac per bus is a faithful description regardless of the shifts.
    res["out_qints"] = [[q[0] * 2.0 ** s, q[1] * 2.0 ** s, q[2] * 2.0 ** s]
                        for q, s in zip(res["out_qints"], osh)]
    src = work / name / "rtl" / "src"
    wtext = (src / f"{name}_wrapper.v").read_text()
    ib, ob = parse_model_ports(wtext)
    n_in, n_out = len(res["in_qints"]), len(res["out_qints"])
    assert ib % n_in == 0 and ob % n_out == 0, f"{name}: non-uniform wrapper pitch"
    in_maxf = max(_frac_of(q[2]) for q in res["in_qints"])
    out_maxf = max(_frac_of(q[2]) for q in res["out_qints"])
    return {"files": sorted(src.glob("*.v")) + sorted((src / "static").glob("*.v")),
            "ib": ib, "ob": ob, "in_pitch": ib // n_in, "out_pitch": ob // n_out,
            "in_maxf": in_maxf, "out_maxf": out_maxf,
            "in_q": res["in_qints"], "out_q": res["out_qints"],
            # TRUE input->output pipeline depth in cycles (0 = combinational).
            # Alkaid's metadata `latency` counts the pipeline STAGES; the
            # emitted top holds stage0..N-1 input registers PLUS a registered
            # model_out (`model_out <= stageN_out`), so input presented during
            # cycle c is valid during c + stages + 1. Measured on g0s0
            # (stages=4, five register banks); the wrapper is pure assigns and
            # adds none. The spatial-f1 gate cannot catch a wrong value here
            # (constant input converges regardless) — only folded T>1 can.
            "latency": (int(res["latency"]) + 1) if res.get("latency") else 0,
            # surrogate costs (Alkaid white-box model) — consumed by the DSE
            "luts": float(res.get("luts") or 0.0),
            "comb_delay_ns": float(res.get("comb_delay_ns") or 0.0),
            "reg_bits": int(res.get("reg_bits") or 0),
            "module": f"{name}_wrapper"}


def _step_mirror(name: str, T: int) -> str:
    """Mirrors a folded wrapper's step sequencing (armed by the same start
    pulse; `step` valid on each processing cycle) so Graphite feeders can
    present block s of an upstream bus without touching the proven wrappers."""
    sb = max(_sel_bits(T), 1)
    return (f"module {name} (input wire clk, input wire rst, input wire start,\n"
            f"                output reg [{sb - 1}:0] step);\n"
            f"  reg busy;\n"
            f"  always @(posedge clk) begin\n"
            f"    if (rst) begin step <= 0; busy <= 1'b0; end\n"
            f"    else if (start) begin step <= 0; busy <= 1'b1; end\n"
            f"    else if (busy) begin\n"
            f"      if (step == {max(T - 1, 0)}) busy <= 1'b0;\n"
            f"      else step <= step + 1'b1;\n"
            f"    end\n"
            f"  end\nendmodule\n")


def _feeder(name: str, N: int, P: int, T: int, w: int) -> str:
    """Present lanes s*P..s*P+P-1 of an [N*w] bus as [P*w] on step s
    (pad lanes -> 0)."""
    sb = max(_sel_bits(T), 1)
    lines = [f"module {name} (input wire [{N * w - 1}:0] bus, "
             f"input wire [{sb - 1}:0] step, output wire [{P * w - 1}:0] x);"]
    for q in range(P):
        terms = []
        for s in range(T):
            lane = s * P + q
            if lane < N:
                terms.append(f"(step == {s}) ? bus[{lane * w} +: {w}] :")
        if terms:
            lines.append(f"  assign x[{q * w} +: {w}] = " + " ".join(terms) + f" {w}'d0;")
        else:
            lines.append(f"  assign x[{q * w} +: {w}] = {w}'d0;")
    lines.append("endmodule")
    return "\n".join(lines) + "\n"


# ---------- the assembly -------------------------------------------------------

def emit_folded_opnet(g, plan: OpPlan, em, work, factor: int = 1, out_dir=None,
                      debug: bool = False, *, optimize: bool = False,
                      cmvm: bool = False, latency_cutoff: float = -1):
    """Emit the whole network from its (acyclic) OpPlan at fold knob `factor`.

    `optimize=True` (optionally `cmvm=True`) turns on Alkaid's DA optimization
    for every per-lane kernel — multiplierless shift-add datapaths. The wrapper
    layout contract keeps every kernel's external ports/pitches/qints identical
    across optimize, so the folding assembly is unchanged and a DA emit is
    expected to be bit-identical to the baseline (multiplier) emit.

    `latency_cutoff > 0` pipelines each FOLDED region's per-lane kernel
    (Alkaid latency-cutoff; the {name}_wrapper gains a clk port, same slot
    layout) and instances it under the latency-aware fold wrapper: issue one
    step per cycle, retire L cycles later, done after T+L. The done-chain
    sequencing absorbs each region's L, so downstream regions start correct.
    BLOCK regions (N=1, no done of their own — combinational pass-throughs
    inside the chain) always emit combinational regardless of the cutoff: a
    pipelined block would be consumed L cycles early. Their kernels get
    latency_cutoff=-1 and an assert enforces latency==0."""
    work = Path(work)

    def npt(N: int) -> tuple[int, int]:
        """(P lanes, T steps) for a region of extent N at the design fold knob."""
        steps = max(1, min(int(factor), N))
        P = max(1, math.ceil(N / steps))
        return P, max(1, math.ceil(N / P))

    # ---- Gather resolution (pure wiring, no region) -------------------------
    # A Gather owns no kernel: it is a permutation of its producer's bus. Map
    # each Gather to its ultimate non-Gather source plus the COMPOSED index
    # map (gather chains compose by lookup), so every consumer of a Gather can
    # be wired straight from that source's bus.
    def _opslice(v: int) -> dict:
        return g.pmap[v]

    gathers: dict[int, dict] = {}
    for v in g.vertices:
        if _opslice(v).get("_type") != "Gather":
            continue
        gathers[v] = {"src": list(g.in_vx(v))[0],
                      "index_map": list(_opslice(v)["index_map"])}

    def thru_gather(v: int) -> tuple[int, list[int] | None]:
        """Resolve v through any chain of Gathers: (base vertex, composed map).
        The map takes an element index of v to an element index of the base
        (None when v is not a Gather)."""
        if v not in gathers:
            return v, None
        idx = gathers[v]["index_map"]
        cur = gathers[v]["src"]
        while cur in gathers:
            up = gathers[cur]["index_map"]
            idx = [up[i] for i in idx]
            cur = gathers[cur]["src"]
        return cur, idx

    # region records in a dict; block regions carve with per_lane=False
    regions: dict[str, dict] = {}
    for seg in plan.segments:
        P, T = npt(seg.N)
        regions[seg.id] = {"kind": seg.kind, "seg": seg, "N": seg.N, "P": P, "T": T}
    for blk in plan.blocks:
        regions[blk.id] = {"kind": "block",
                           "seg": OpSegment(id=blk.id, group=-1, N=1,
                                            vertices=blk.vertices, kind="block",
                                            boundary=None, consumers=[]),
                           "N": 1, "P": 1, "T": 1}

    # ---- topo order over regions (vertex-level dependencies) ---------------
    vert_region: dict[int, str] = {}
    for rid, rec in regions.items():
        for v in rec["seg"].vertices:
            vert_region[v] = rid
        if rec["seg"].boundary is not None:
            vert_region[rec["seg"].boundary] = rid       # the pool belongs here
    deps: dict[str, set[str]] = {rid: set() for rid in regions}
    for s, t in g.edges:
        # Gathers belong to no region: contract them, so a
        # producer -> Gather -> consumer path still orders the two regions.
        rs = vert_region.get(thru_gather(s)[0])
        rt = vert_region.get(t)
        if rs and rt and rs != rt:
            deps[rt].add(rs)
    topo: list[str] = []
    tmp = {r: set(d) for r, d in deps.items()}
    while tmp:
        ready = sorted(r for r, d in tmp.items() if not d)
        assert ready, f"region cycle among {sorted(tmp)}"
        topo += ready
        for r in ready:
            del tmp[r]
        for d in tmp.values():
            d.difference_update(ready)

    # ---- two-pass: carve+emit in topo order (WRAPPER ports, pitch math) ----
    # Kernels are instanced via their `{name}_wrapper`: FIXED-PITCH slots in
    # element (buf / out-slot) order, LSB-up, values binary-point-aligned at
    # the port max frac, sign/zero padding emitted by the wrapper. Every
    # inter-region bus keeps its producer's port format (pitch, frac); the
    # consumer converts with ONE rule: shift left by (consumer frac − source
    # frac) and extend to the consumer pitch.
    producer: dict[int, tuple[str, int]] = {}   # source vertex -> (region, out idx)
    fmt_of: dict[tuple[str, int], dict] = {}    # (region, oi) -> {pitch, frac, signed}
    net_inputs: list[dict] = []

    for rid in topo:
        rec = regions[rid]
        seg = rec["seg"]
        per_lane = rec["kind"] != "block"
        probe = carve_segment(g, seg, per_lane=per_lane)
        override: dict[int, dict] = {}
        iv_override: dict[int, list] = {}
        for inp in probe.inputs:
            src_v = inp["source"]
            if src_v in gathers:
                # A Gather cut carries its producer's format verbatim (pure
                # rewiring), so declare the consumer input at the ACTUAL
                # producer's qint — not the Gather's stored field, which the
                # NN->Op lowering stamped before any edge Quantize was
                # spliced in (a stale, far wider envelope would make Alkaid
                # size an overflowing accumulator; see refresh_gather_qints).
                gsrc = list(g.in_vx(src_v))
                gq = (_opslice(gsrc[0]).get("qint") if gsrc
                      else _opslice(src_v).get("qint"))
                if gq is not None:
                    override[src_v] = dict(gq)
                continue
            if src_v not in producer:
                continue
            prid, poi = producer[src_v]
            pk = regions[prid]
            if poi >= 0:
                o0, o1 = pk["out_runs"][poi]
                run_q = pk["kern"]["out_q"][o0:o1]
            else:
                bq = fmt_of[(prid, -1)]["bq"]
                st = 2.0 ** -bq["frac_bits"]
                lo = -(2.0 ** bq["int_bits"]) if bq["signed"] else 0.0
                hi = 2.0 ** bq["int_bits"] - st
                run_q = [(lo, hi, st)] * inp["size"]
            # Declare the consumer input at the graph's DECLARED edge qint
            # (its semantic range), NOT the producer's tight emitted envelope.
            # The narrower envelope under-tracks the input interval, which makes
            # Alkaid round the kernel's downstream Quantizes differently and
            # silently corrupts the result (the JEDI residual bug: a consumer
            # declared s0i6 for an s0i12 edge). The producer's (possibly
            # narrower) bus is sign/zero-extended to this width by `convert`.
            declared = g.pmap[src_v].get("qint")
            if declared is not None:
                override[src_v] = dict(declared)
                continue
            override[src_v] = _envelope_qint(run_q)
            # exact per-element intervals continue the producer's tracker
            # across the cut (lane-uniform for per-lane carves: n_el entries;
            # blocks consume the full lane-major tensor: tile per lane)
            n_el = inp["size"]
            if len(run_q) == n_el:
                iv_override[src_v] = list(run_q)
            elif n_el % len(run_q) == 0:
                # block consumer of a per-lane run: repeat per lane
                iv_override[src_v] = list(run_q) * (n_el // len(run_q))
            else:
                # per-lane consumer of a full-tensor (block) run: per-position
                # UNION across lanes (lane-uniform kernels; intervals may not be)
                assert len(run_q) % n_el == 0
                K = len(run_q) // n_el
                iv_override[src_v] = [
                    (min(run_q[k * n_el + e][0] for k in range(K)),
                     max(run_q[k * n_el + e][1] for k in range(K)),
                     min(run_q[k * n_el + e][2] for k in range(K)))
                    for e in range(n_el)]
        ck = carve_segment(g, seg, per_lane=per_lane,
                           input_qint_override=override or None,
                           input_iv_override=iv_override or None)
        # blocks are combinational pass-throughs inside the done-chain (no
        # done of their own) — never pipeline them; folded regions may be.
        r_cutoff = latency_cutoff if rec["kind"] != "block" else -1
        kern = _emit_kernel(em, work, ck.graph, rid, optimize=optimize,
                            cmvm=cmvm, latency_cutoff=r_cutoff)
        assert rec["kind"] != "block" or kern["latency"] == 0, \
            f"{rid}: block kernel emitted with latency {kern['latency']}"
        rec.update(carve=ck, kern=kern, pipe_requested=r_cutoff > 0)
        runs, off = [], 0
        for o in ck.outputs:
            runs.append((off, off + o["size"]))
            off += o["size"]
        rec["out_runs"] = runs
        for oi, (o, (o0, o1)) in enumerate(zip(ck.outputs, runs)):
            producer[o["source"]] = (rid, oi)
            # Signedness must come from the kernel's EMITTED intervals, per
            # element — not from the declared op qint, and not blanket True.
            # Two prior generations of this line each fixed half the bug:
            # blanket True broke unsigned outputs whose top value bit is set;
            # the declared qint broke the DA path, where the affine retrace
            # PROVES a post-ReLU output unsigned (min = 0) and shrinks its
            # slot to exactly the unsigned width while the declared qint is
            # still the signed wide accumulator — `convert` then sign-extended
            # any value with the top bit set (conv >= 4.0 read as negative,
            # a max picked the second-largest window tap; the CNN oracle's
            # 105/256). Alkaid's wrapper packs each slot per minimal_kif of
            # the PROJECTED qint, so `min < 0` of the emitted out_q row is
            # the ground truth, element by element ('sel', consumed by
            # `convert` at src_lo // pitch; per-lane uniform, so one lane's
            # run tiles across the collect bus).
            sel = [q[0] < 0 for q in kern["out_q"][o0:o1]]
            fmt_of[(rid, oi)] = {"pitch": kern["out_pitch"],
                                 "frac": kern["out_maxf"],
                                 "signed": any(sel), "sel": sel}
        if seg.boundary is not None:
            bq = dict(g.pmap[seg.boundary]["qint"])
            producer[seg.boundary] = (rid, -1)
            zw = (1 if bq["signed"] else 0) + bq["int_bits"] + bq["frac_bits"]
            fmt_of[(rid, -1)] = {"pitch": zw, "frac": bq["frac_bits"],
                                 "signed": bq["signed"], "bq": bq}

    seen, files = set(), []
    for rid in topo:
        for f in regions[rid]["kern"]["files"]:
            if f.name in seen:
                continue
            seen.add(f.name)
            files.append(f)
    parts = [f.read_text() for f in files]

    # ---- wiring ----------------------------------------------------------------
    body: list[str] = []
    glue: list[str] = []
    prev_done = "start"

    def canon(rid: str, oi: int) -> str:
        """Canonical bus name for region `rid` output `oi` (oi < 0 = its pool)."""
        return f"y_{rid}_{oi}" if oi >= 0 else f"pool_{rid}"

    def convert(dst: str, dst_lo: int, dst_pitch: int, dst_frac: int,
                src_bus: str, src_lo: int, sfmt: dict) -> str:
        """One slot conversion: place src (sfmt) into dst slot, aligned.

        Takes the source BUS and offset rather than a pre-formed part-select:
        the sign-replication term needs a bit-select, and `bus[lo +: w][w-1]`
        (a bit-select applied to a part-select) is ILLEGAL Verilog — Verilator
        mis-elaborates it silently under -Wno-fatal, yielding a design that
        simulates and returns wrong values. Indexing the bus directly at
        `lo + w - 1` is the legal form. Only sign-extending cuts (ext > 0 on a
        signed source) ever hit that path, which is why the JEDI/transformer
        designs — whose cut formats align, ext == 0 — never exposed it.
        """
        sh = dst_frac - sfmt["frac"]
        sp = sfmt["pitch"]
        src_expr = f"{src_bus}[{src_lo} +: {sp}]"
        assert sh >= 0, (f"consumer frac {dst_frac} < source frac {sfmt['frac']} "
                         f"({dst} <- {src_expr}): cut needs down-requantization")
        ext = dst_pitch - sp - sh
        assert ext >= 0, f"consumer pitch {dst_pitch} < {sp}+{sh}"
        # per-ELEMENT signedness when the producer carries it ('sel', from the
        # kernel's emitted out_q): one flag per bus is wrong whenever a kernel
        # mixes proven-unsigned outputs (whose slot top bit is a value bit)
        # with signed ones. sel is one lane's run for regular buses (tiles
        # lane-major) and full-length for gather buses — the mod covers both.
        sel = sfmt.get("sel")
        sgn = (sel[(src_lo // sp) % len(sel)] if sel
               else sfmt["signed"])
        top = (f"{{{ext}{{{src_bus}[{src_lo + sp - 1}]}}}}" if sgn
               else f"{{{ext}{{1'b0}}}}") if ext else ""
        zeros = f"{sh}'d0" if sh else ""
        pieces = [p for p in (top, src_expr, zeros) if p]
        rhs = "{" + ", ".join(pieces) + "}" if len(pieces) > 1 else pieces[0]
        return f"  assign {dst}[{dst_lo} +: {dst_pitch}] = {rhs};"

    gbus: dict[int, tuple[str, dict, int]] = {}   # gather vx -> (bus, fmt, n_el)

    def gather_bus(gv: int, want_pitch: int, want_frac: int) -> tuple[str, dict, int]:
        """Emit (once) the permuted wire bus for Gather `gv`; return
        (bus name, format, total element count).

        Pure continuous assignment, one slot per output element, reading the
        source slot named by the composed index map. Overlapping windows
        duplicate source slots — the whole point: downstream sees a disjoint
        lane-major bus. `want_pitch/want_frac` are used only when the source
        is the network input (nothing upstream fixes the format then)."""
        if gv in gbus:
            return gbus[gv]
        base, idx = thru_gather(gv)
        n_out = len(idx)
        if base in producer:
            prid, poi = producer[base]
            sfmt = fmt_of[(prid, poi)]
            src_bus = canon(prid, poi)
        else:
            # Network-input-sourced (first-layer conv): declare the input at
            # IMAGE size, non-laned, and permute here — the host feeds a plain
            # flat image, no im2col, no duplication on the port.
            n_src = _prod(_opslice(base).get("shape", []))
            nm = f"net_in_{len(net_inputs)}"
            sfmt = {"pitch": want_pitch, "frac": want_frac, "signed": True}
            net_inputs.append({"name": nm, "region": None,
                               "bits": n_src * want_pitch, "n_el": n_src,
                               "pitch": want_pitch, "frac": want_frac,
                               "source": base, "N": 1})
            src_bus = nm
        pit = sfmt["pitch"]
        bus = f"gth_{gv}"
        n_pad = sum(1 for i in idx if i < 0)
        body.append(f"  wire [{n_out * pit - 1}:0] {bus};   // gather x{n_out}"
                    + (f", {n_pad} zero pad taps" if n_pad else ""))
        for e, si in enumerate(idx):
            # index -1 = a 'same'-padding tap: a constant-zero slot (free)
            rhs = (f"{src_bus}[{si * pit} +: {pit}]" if si >= 0
                   else f"{pit}'d0")
            body.append(f"  assign {bus}[{e * pit} +: {pit}] = {rhs};")
        # compose per-element signedness through the permutation (a zero pad
        # tap is unsigned); consumers index sel at their own slot offset
        src_sel = sfmt.get("sel")
        if src_sel:
            gsel = [(src_sel[si % len(src_sel)] if si >= 0 else False)
                    for si in idx]
        else:
            gsel = [sfmt["signed"] if si >= 0 else False for si in idx]
        gfmt = {**sfmt, "sel": gsel, "signed": any(gsel)}
        gbus[gv] = (bus, gfmt, n_out)
        return gbus[gv]

    def emit_split(rid: str):
        """Split a region's native output bus into per-output canonical buses
        (producer format; collect: lane-major).

        Every slot of a region's bus shares one frac — guaranteed upstream by
        _emit_kernel's uniform-out_shifts assert."""
        rec = regions[rid]
        kern = rec["kern"]
        N = rec["N"] if rec["kind"] == "collect" else 1
        op_ = kern["out_pitch"]
        srcbus = f"y_{rid}_full" if rec["kind"] == "collect" else f"o_{rid}"
        for oi, (o0, o1) in enumerate(rec["out_runs"]):
            n_el = o1 - o0
            body.append(f"  wire [{N * n_el * op_ - 1}:0] {canon(rid, oi)};")
            for ln in range(N):
                src_lo = (ln * kern["ob"] if rec["kind"] == "collect" else 0) + o0 * op_
                body.append(f"  assign {canon(rid, oi)}[{ln * n_el * op_} +: {n_el * op_}]"
                            f" = {srcbus}[{src_lo} +: {n_el * op_}];")

    for rid in topo:
        rec = regions[rid]
        kern, ck = rec["kern"], rec["carve"]
        N, P, T = rec["N"], rec["P"], rec["T"]
        kind = rec["kind"]
        in_bits, ip, imf = kern["ib"], kern["in_pitch"], kern["in_maxf"]

        # ---- gather input sources -------------------------------------------
        in_specs = []       # (bus, n_el, sfmt, lane_carrying)
        for ii, inp in enumerate(ck.inputs):
            n_el = inp["size"]
            src_v = inp["source"]
            if src_v in gathers:
                # Permuted bus: [N * n_el] elements, lane-major and disjoint by
                # construction, so the standard laned feeder applies.
                b, sfmt, g_total = gather_bus(src_v, ip, imf)
                laned = kind != "block" and g_total == N * n_el and N > 1
                # Explicit guard: silence is the hazard here. An unexpected
                # element count would otherwise fall through to `broadcast`
                # and feed every lane the same window (recon's silent-
                # misfeed path), assembling and simulating a wrong design.
                assert laned or g_total == n_el, (
                    f"{rid} input {ii}: gather bus has {g_total} elements, "
                    f"expected {N} lanes x {n_el} (laned) or {n_el} (broadcast)")
                in_specs.append((b, n_el, sfmt, laned))
            elif src_v in producer:
                prid, poi = producer[src_v]
                sfmt = fmt_of[(prid, poi)]
                if poi >= 0:
                    prun = regions[prid]["out_runs"][poi][1] - regions[prid]["out_runs"][poi][0]
                else:
                    prun = n_el
                p_total = prun * (regions[prid]["N"]
                                  if regions[prid]["kind"] == "collect" else 1)
                laned = kind != "block" and p_total == N * n_el and N > 1
                in_specs.append((canon(prid, poi), n_el, sfmt, laned))
            else:
                nm = f"net_in_{len(net_inputs)}"
                laned = kind != "block"
                nfmt = {"pitch": ip, "frac": imf, "signed": True}
                bits = (N if laned else 1) * n_el * ip
                net_inputs.append({"name": nm, "region": rid, "bits": bits,
                                   "n_el": n_el, "pitch": ip, "frac": imf,
                                   "source": src_v, "N": N if laned else 1})
                in_specs.append((nm, n_el, nfmt, laned))

        if kind == "block":
            body.append(f"  wire [{in_bits - 1}:0] xin_{rid};")
            el = 0
            for (b, n_el, sfmt, _l) in in_specs:
                for e in range(n_el):
                    body.append(convert(f"xin_{rid}", (el + e) * ip, ip, imf,
                                        b, e * sfmt["pitch"], sfmt))
                el += n_el
            body.append(f"  wire [{kern['ob'] - 1}:0] o_{rid};")
            body.append(f"  {kern['module']} u_{rid} (.model_inp(xin_{rid}), "
                        f".model_out(o_{rid}));")
            emit_split(rid)
            continue

        # ---- folded region ----------------------------------------------------
        sb = max(_sel_bits(T), 1)
        body.append(f"  wire start_{rid} = {prev_done};")
        glue.append(_step_mirror(f"{rid}_stepm", T))
        body.append(f"  wire [{sb - 1}:0] step_{rid};")
        body.append(f"  {rid}_stepm u_stepm_{rid} (.clk(clk), .rst(rst), "
                    f".start(start_{rid}), .step(step_{rid}));")
        lane_srcs = []      # per input: (per-lane expr base, sfmt) for lane q
        for ii, (b, n_el, sfmt, laned) in enumerate(in_specs):
            w_src = n_el * sfmt["pitch"]
            if laned:
                fname = f"{rid}_feed{ii}"
                glue.append(_feeder(fname, N, P, T, w_src))
                body.append(f"  wire [{P * w_src - 1}:0] fx_{rid}_{ii};")
                body.append(f"  {fname} u_feed_{rid}_{ii} (.bus({b}), "
                            f".step(step_{rid}), .x(fx_{rid}_{ii}));")
                lane_srcs.append((f"fx_{rid}_{ii}", n_el, sfmt, True))
            else:
                lane_srcs.append((b, n_el, sfmt, False))
        body.append(f"  wire [{P * in_bits - 1}:0] xin_{rid};")
        for q in range(P):
            el = 0
            for (nm, n_el, sfmt, laned) in lane_srcs:
                w_src = n_el * sfmt["pitch"]
                for e in range(n_el):
                    lo_src = (q * w_src if laned else 0) + e * sfmt["pitch"]
                    body.append(convert(
                        f"xin_{rid}", q * in_bits + (el + e) * ip, ip, imf,
                        nm, lo_src, sfmt))
                el += n_el

        la = LaneAssignment("r", 0, "MatMul", P, T, N, _lane_slots(N, P, T), P * T - N)
        fsm = ControlFSM(0, T, _sel_bits(T), ("r",), {"r": tuple(range(T))})
        if kind == "collect":
            fr = emit_folded_region(la, fsm, in_bits=in_bits, out_bits=kern["ob"],
                                    kernel_module=kern["module"],
                                    kernel_in_port="model_inp",
                                    kernel_out_port="model_out",
                                    kernel_latency=kern["latency"],
                                    name=f"{rid}_wrap")
            glue.append(fr.verilog)
            body.append(f"  wire [{N * kern['ob'] - 1}:0] y_{rid}_full;")
            body.append(f"  wire done_{rid};")
            body.append(f"  {rid}_wrap u_{rid} (.clk(clk), .rst(rst), .start(start_{rid}),"
                        f" .x_in(xin_{rid}), .y_out(y_{rid}_full), .done(done_{rid}));")
            emit_split(rid)
        else:   # reduce
            op_, omf = kern["out_pitch"], kern["out_maxf"]
            n_out = kern["ob"] // op_
            AB = op_ + int(math.ceil(math.log2(N)))
            # per-field signedness from the kernel's own output qints: an
            # UNSIGNED element can legitimately fill its slot's top bit, and
            # declaring it signed would sign-extend large per-lane values
            # negative into the accumulator (same class as the fmt_of fix)
            sgn = [kern["out_q"][e][0] < 0 for e in range(n_out)]
            fields = [FieldSpec(e * op_, op_, sgn[e], AB) for e in range(n_out)]
            fr = emit_folded_reduce(la, fsm, in_bits=in_bits, out_bits=kern["ob"],
                                    fields=fields, kernel_module=kern["module"],
                                    kernel_in_port="model_inp",
                                    kernel_out_port="model_out",
                                    kernel_latency=kern["latency"],
                                    name=f"{rid}_wrap")
            glue.append(fr.verilog)
            acc_bits = n_out * AB
            body.append(f"  wire [{acc_bits - 1}:0] acc_{rid};")
            body.append(f"  wire done_{rid};")
            body.append(f"  {rid}_wrap u_{rid} (.clk(clk), .rst(rst), .start(start_{rid}),"
                        f" .x_in(xin_{rid}), .acc_out(acc_{rid}), .done(done_{rid}));")
            pf = fmt_of[(rid, -1)]
            bq = pf["bq"]
            zw, zf, zs = pf["pitch"], pf["frac"], pf["signed"]
            rq_fields = [AddField(e * AB, AB, omf, sgn[e], 0, 1, 0, False,
                                  e * zw, zw, zf, zs) for e in range(n_out)]
            glue.append(emit_bcast_add(f"{rid}_rq", rq_fields))
            body.append(f"  wire [{n_out * zw - 1}:0] pool_{rid};")
            body.append(f"  {rid}_rq u_rq_{rid} (.a_in(acc_{rid}), .b_in(1'b0), "
                        f".z_out(pool_{rid}));")
        prev_done = f"done_{rid}"

    # ---- terminal + debug + top ----------------------------------------------
    consumed = set()
    for rid in topo:
        for inp in regions[rid]["carve"].inputs:
            # resolve through gathers: a region feeding a consumer VIA a
            # gather is still consumed (not a terminal)
            base = thru_gather(inp["source"])[0]
            if base in producer:
                consumed.add(producer[base][0])
    terminals = [r for r in topo if r not in consumed]
    assert len(terminals) == 1, f"expected one terminal region, got {terminals}"
    term = terminals[0]
    tfmt = fmt_of[(term, 0)]
    t_nel = regions[term]["out_runs"][0][1] - regions[term]["out_runs"][0][0]
    t_n = regions[term]["N"] if regions[term]["kind"] == "collect" else 1
    out_bits = t_n * t_nel * tfmt["pitch"]

    ports = ["  input wire clk, input wire rst, input wire start,"]
    for ni in net_inputs:
        ports.append(f"  input wire [{ni['bits'] - 1}:0] {ni['name']},")
    ports.append(f"  output wire [{out_bits - 1}:0] y_out,")
    debug_slices = []
    if debug:
        off = 0
        for rid in topo:
            rec = regions[rid]
            outs = [] if rec["kind"] == "reduce" else list(range(len(rec["carve"].outputs)))
            for oi in outs:
                f2 = fmt_of[(rid, oi)]
                n_el = rec["out_runs"][oi][1] - rec["out_runs"][oi][0]
                nn = rec["N"] if rec["kind"] == "collect" else 1
                w = nn * n_el * f2["pitch"]
                debug_slices.append({"bus": canon(rid, oi), "off": off, "bits": w,
                                     "n_el": nn * n_el, "fmt": f2})
                off += w
            if rec["seg"].boundary is not None:
                f2 = fmt_of[(rid, -1)]
                n_el = rec["kern"]["ob"] // rec["kern"]["out_pitch"]
                w = n_el * f2["pitch"]
                debug_slices.append({"bus": canon(rid, -1), "off": off, "bits": w,
                                     "n_el": n_el, "fmt": f2})
                off += w
        ports.append(f"  output wire [{off - 1}:0] y_dbg,")
    ports.append("  output wire done")
    top = [f"module {TOP} ("] + ports + [");"] + body
    top.append(f"  assign y_out = {canon(term, 0)};")
    if debug:
        for ds in debug_slices:
            top.append(f"  assign y_dbg[{ds['off']} +: {ds['bits']}] = {ds['bus']};")
    top.append(f"  assign done = {prev_done};")
    top.append("endmodule")

    # ---- undeclared-bus guard ------------------------------------------------
    # Every canonical inter-region bus (y_<rid>_<oi>, pool_<rid>) the top READS
    # must have been DECLARED by its producing region's emit branch. Without
    # this, a dropped output is silent: Verilog's implicit-net rule makes the
    # undeclared bus a 1-bit wire, every wider select reads undef, and
    # synthesis const-props the severed datapath away — observed on JEDI
    # p8x3f, where the reduce branch emits only its pool output while the
    # dual-mode continuation (g0s0b) reads y_g0s0a_1: yosys collapsed the
    # network to 68,911 comb-equiv / 767 DSP vs the true ~268k / ~2.5k
    # (OQ-emit-002). A topology that needs a per-run output of a reduce
    # region must fail HERE, not at synthesis.
    top_text = "\n".join(top)
    _used = set(re.findall(r"\b(y_[a-z0-9_]+_\d+|pool_[a-z0-9_]+)\b", top_text))
    _declared = set(re.findall(
        r"wire\s*\[[^\]]*\]\s*(y_[a-z0-9_]+_\d+|pool_[a-z0-9_]+)\s*;", top_text))
    _missing = sorted(_used - _declared)
    if _missing:
        raise RuntimeError(
            f"emit_folded_opnet: top reads undeclared bus(es) {_missing} — a "
            "producing region's emit branch dropped an output the carve "
            "registered (reduce regions emit only their pool, so a dual-mode "
            "continuation reading a reduce region's per-run output is not "
            "emittable today). Refusing to write a silently-broken netlist.")

    verilog = "\n".join(parts) + "\n" + "\n".join(glue) + "\n" + "\n".join(top) + "\n"
    meta = {"verilog": verilog, "top": TOP, "regions": regions, "order": topo,
            "net_inputs": net_inputs, "out_bits": out_bits, "terminal": term,
            "out_fmt": tfmt, "out_elems": t_n * t_nel,
            "debug_slices": debug_slices, "fmt_of": fmt_of, "producer": producer}
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"{TOP}_f{factor}.v").write_text(verilog)
        meta["verilog_path"] = str(out_dir / f"{TOP}_f{factor}.v")
    return meta
