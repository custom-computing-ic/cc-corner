"""Folded dense layer — output-neuron tiling (the sibling of fold_emit.py).

Where the particle fold (`fold_emit.py`) reuses one BAKED-CONSTANT Alkaid kernel
across lanes that all share it, this reuses Q generic MAC processing-elements
across the ceil(F_out/Q) tiles of a dense layer's OUTPUT-NEURON loop. Each output
neuron has DIFFERENT weights, so they cannot be baked into logic — they live in a
weight ROM the FSM steps through (`$readmemh`). This is deliberately NOT an Alkaid
kernel: it is the "time-multiplex where symmetry is absent" half of the hybrid
backend (particle fold where lanes share a kernel; neuron tiling where they do
not). See wiki questions/dense-output-neuron-fold.

The IR side is `fold_plan.annotate_neuron_folds` (the `neuron_fold` namespace);
this module is the emit side it drives.

Fixed-point contract: a dense layer computes, per output neuron i,

    y[i] = requant_i( bias[i] + sum_j x[j] * W[i, j] )

  - x   : F_in values, uniform `x_frac` frac bits, `x_bits` wide, `x_signed`
          (real JEDI tail inputs are UNSIGNED — post-ReLU, iq_kif k=0). Held
          constant across steps (the fold is over OUTPUTS, not inputs).
  - W   : F_out x F_in signed integers on a uniform `w_frac` grid (the kernel
          quantizer — measured uniform per layer, so per-element weight fracs are
          NOT needed here).
  - acc : grid = x_frac + w_frac; bias pre-aligned to it in the ROM.
  - out : PER-NEURON grid via `out_kif` = [(k,int,frac), ...] (the real
          `__iqkif` edge quantiser), or a uniform (`out_bits`,`out_frac`,
          `out_signed`) grid. Round-half-up + clip, matching Op-IR Add +
          edge-Quantize exactly (as `emit_bcast_add`). The per-neuron requant
          params (shift + clip bounds) travel in the ROM word alongside the
          weights, so one reused PE serves neurons with different output grids.

Handshake mirrors `emit_folded_reduce`: `start` arms, processing runs
T = ceil(F_out / Q) cycles, `done` pulses on the last step, outputs valid then.
Fold-invariance is the correctness criterion: every Q in [1, F_out] must be
bit-identical (and equal to the numpy oracle `dense_oracle`).
"""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class FoldedDense:
    """Emitted Verilog for one neuron-tiled dense layer + its weight memfiles."""
    name: str
    verilog: str
    memfiles: dict[str, str]      # filename -> hex content ($readmemh)
    F_in: int
    F_out: int
    Q: int
    T: int
    x_bits: int
    out_bits: int                 # uniform output-slot width (max over neurons)
    rom_word_bits: int
    acc_bits: int


# ---------- fixed-point helpers ---------------------------------------------

def _signed_width(lo: int, hi: int) -> int:
    """Min bits of a two's-complement signed field holding [lo, hi]."""
    b = 2
    while not (-(1 << (b - 1)) <= lo and hi <= (1 << (b - 1)) - 1):
        b += 1
    return b


def _twos(v: int, bits: int) -> int:
    """Two's-complement bit pattern of `v` in `bits` bits."""
    return int(v) & ((1 << bits) - 1)


def _is_pruned(t) -> bool:
    """A per-feature quant (k,int,frac) is PRUNED when int+frac <= 0 — its raw
    integer range is empty, so it can represent ONLY zero (a feature the trained
    edge quant kills; Alkaid drops these). We treat it as a hard 0."""
    _, i, f = t
    return int(i) + int(f) <= 0


def _grid(k, i, f) -> tuple[bool, int, int, int, int]:
    """(signed, bits, frac, clip_lo, clip_hi) for a NON-pruned quant."""
    signed = bool(k)
    bits = int(i) + int(f) + (1 if signed else 0)
    if signed:
        hi, lo = (1 << (bits - 1)) - 1, -(1 << (bits - 1))
    else:
        hi, lo = (1 << bits) - 1, 0
    return signed, bits, int(f), lo, hi


def _out_grids(F_out, *, out_kif, out_bits, out_frac, out_signed):
    """Per-neuron (frac, clip_lo, clip_hi) + uniform slot width + pruned flags.
    Per-neuron `out_kif` (list of (k,int,frac)) or a uniform grid. A pruned
    output neuron (int+frac<=0) is forced to 0 (clip [0,0])."""
    if out_kif is not None:
        assert len(out_kif) == F_out, "out_kif length != F_out"
        per, widths, pruned = [], [], []
        for t in out_kif:
            if _is_pruned(t):
                per.append((0, 0, 0)); widths.append(1); pruned.append(True)
            else:
                _, b, f, lo, hi = _grid(*t)
                per.append((f, lo, hi)); widths.append(b); pruned.append(False)
        slot = max(widths)
    else:
        assert out_bits is not None and out_frac is not None, \
            "uniform output needs out_bits + out_frac"
        _, _, f, lo, hi = _grid(1 if out_signed else 0,
                                out_bits - out_frac - (1 if out_signed else 0),
                                out_frac)
        per = [(out_frac, lo, hi)] * F_out
        slot, pruned = out_bits, [False] * F_out
    return per, slot, pruned


def _in_grids(F_in, *, in_kif, x_frac):
    """Per-feature (frac, signed), common input frac (over LIVE features), and
    pruned flags. Either per-feature `in_kif` (list of (k,int,frac)) or a uniform
    `x_frac`. Pruned features (int+frac<=0) represent only 0 and are excluded."""
    if in_kif is not None:
        assert len(in_kif) == F_in, "in_kif length != F_in"
        pr = [_is_pruned(t) for t in in_kif]
        fr = [int(f) for (_, _, f) in in_kif]
        sg = [bool(k) for (k, _, _) in in_kif]
        live = [fr[j] for j in range(F_in) if not pr[j]]
        return fr, sg, (max(live) if live else 0), pr
    return None, None, x_frac, [False] * F_in


def dense_oracle(x, W, b, *, x_frac=None, w_frac, b_frac, x_signed=True,
                 in_kif=None, out_kif=None, out_bits=None, out_frac=None,
                 out_signed=True, round_half_up=True) -> list[int]:
    """Integer fixed-point reference for one dense layer — the bit-exact oracle
    the emitted RTL must match (round-half-up via add-half-LSB + arithmetic
    shift, then per-neuron clip). Semantics identical to the emitted PE. Inputs
    are per-feature (`in_kif`) or uniform (`x_frac`)."""
    F_out, F_in = len(W), len(x)
    ifr, _isg, common_xf, pin = _in_grids(F_in, in_kif=in_kif, x_frac=x_frac)
    acc_frac = common_xf + w_frac
    assert acc_frac >= b_frac, "bias grid finer than accumulator (unsupported)"
    bal = [int(bi) << (acc_frac - b_frac) for bi in b]
    per, _, pout = _out_grids(F_out, out_kif=out_kif, out_bits=out_bits,
                              out_frac=out_frac, out_signed=out_signed)
    y = []
    for i in range(F_out):
        if pout[i]:                              # pruned output neuron -> 0
            y.append(0); continue
        if ifr is None:
            acc = bal[i] + sum(int(x[j]) * int(W[i][j]) for j in range(F_in))
        else:                                    # align each LIVE input to common frac
            acc = bal[i] + sum((int(x[j]) << (common_xf - ifr[j])) * int(W[i][j])
                               for j in range(F_in) if not pin[j])
        of, lo, hi = per[i]
        d = acc_frac - of
        assert d >= 0, "output frac finer than accumulator (unsupported)"
        half = (1 << (d - 1)) if (round_half_up and d > 0) else 0
        q = (acc + half) >> d
        y.append(max(lo, min(hi, q)))
    return y


# ---------- the emitter ------------------------------------------------------

def emit_folded_dense(name: str, W, b, *, x_bits: int, x_frac: int | None = None,
                      w_frac: int, b_frac: int, Q: int, x_signed: bool = True,
                      in_kif=None, out_kif=None, out_bits: int | None = None,
                      out_frac: int | None = None, out_signed: bool = True,
                      round_half_up: bool = True,
                      mem_name: str | None = None) -> FoldedDense:
    """Emit a neuron-tiled dense layer: Q MAC PEs + a weight ROM stepped over
    T = ceil(F_out / Q) cycles.

    `W` is F_out x F_in signed integers (kernel grid `w_frac`); `b` is F_out
    signed integers on grid `b_frac`. Output grid is per-neuron via `out_kif`
    (the real `__iqkif`) or uniform via (`out_bits`,`out_frac`,`out_signed`).
    Returns the Verilog + the `$readmemh` memfile the caller writes beside sim.
    """
    F_out = len(W)
    F_in = len(W[0]) if F_out else 0
    assert all(len(row) == F_in for row in W), "ragged weight matrix"
    assert len(b) == F_out, "bias length != F_out"
    assert 1 <= Q <= F_out, f"Q={Q} outside [1, {F_out}]"
    T = math.ceil(F_out / Q)
    sb = max((T - 1).bit_length(), 1)
    mem = mem_name or f"{name}_w.mem"

    flatW = [W[i][j] for i in range(F_out) for j in range(F_in)]
    w_bits = _signed_width(min(flatW, default=0), max(flatW, default=0))

    # input grids: per-feature (in_kif) or uniform (x_frac + x_signed).
    # Pruned features (int+frac<=0) contribute a hard 0 (Alkaid drops them).
    ifr, isg, common_xf, pin = _in_grids(F_in, in_kif=in_kif, x_frac=x_frac)
    if ifr is None:
        in_shifts = [0] * F_in
        in_signed = [x_signed] * F_in
    else:
        in_shifts = [(common_xf - ifr[j]) if not pin[j] else 0 for j in range(F_in)]
        in_signed = isg
    xw = max((x_bits + (0 if in_signed[j] else 1) + in_shifts[j]
              for j in range(F_in) if not pin[j]), default=x_bits + 1)
    prod_bits = xw + w_bits

    acc_frac = common_xf + w_frac
    assert acc_frac >= b_frac, "bias grid finer than accumulator (unsupported)"
    bal = [int(bi) << (acc_frac - b_frac) for bi in b]

    per, out_slot, pout = _out_grids(F_out, out_kif=out_kif, out_bits=out_bits,
                                     out_frac=out_frac, out_signed=out_signed)
    shifts = []
    for i in range(F_out):
        if pout[i]:                              # pruned: clip [0,0] forces y=0
            shifts.append(0); continue
        of, lo, hi = per[i]
        d = acc_frac - of
        assert d >= 0, f"neuron {i}: output frac {of} finer than acc {acc_frac}"
        shifts.append(d)

    # accumulator width: F_in products + bias + round-half carry headroom
    acc_bits = max(prod_bits + max((F_in - 1).bit_length(), 0) + 2,
                   _signed_width(min(bal, default=0), max(bal, default=0)) + 1,
                   max(shifts, default=0) + 2)
    sw = max(max(shifts, default=0).bit_length(), 1)

    rom_wbits = F_in * w_bits
    OFF_B = rom_wbits
    OFF_S = OFF_B + acc_bits
    OFF_LO = OFF_S + sw
    OFF_HI = OFF_LO + acc_bits
    romw = OFF_HI + acc_bits
    addr_bits = max((F_out - 1).bit_length(), 1)

    def _xe(j: int) -> str:
        """Feature j read from its uniform slot, sign-adjusted and left-shifted
        onto the common input frac (per-feature align for in_kif)."""
        s = f"x_in[{j}*{x_bits} +: {x_bits}]"
        se = f"$signed({s})" if in_signed[j] else f"$signed({{1'b0, {s}}})"
        return f"({se} <<< {in_shifts[j]})" if in_shifts[j] else se

    # ---- per-neuron MAC PE (combinational; requant params from the ROM) -----
    P = []
    P.append(f"// dense MAC PE for {name}: y = clip(requant(bias + sum_j x[j]*w[j]))")
    P.append(f"//   F_in={F_in} x_bits={x_bits}({'s' if x_signed else 'u'}) "
             f"w_bits={w_bits} acc_bits={acc_bits} -> slot {out_slot}b, acc_frac={acc_frac}")
    P.append(f"module {name}_pe (")
    P.append(f"    input  wire [{F_in * x_bits - 1}:0] x_in,")
    P.append(f"    input  wire [{rom_wbits - 1}:0] wrow,")
    P.append(f"    input  wire signed [{acc_bits - 1}:0] bias,")
    P.append(f"    input  wire [{sw - 1}:0] shift,")
    P.append(f"    input  wire signed [{acc_bits - 1}:0] clip_lo,")
    P.append(f"    input  wire signed [{acc_bits - 1}:0] clip_hi,")
    P.append(f"    output wire [{out_slot - 1}:0] y")
    P.append(");")
    for j in range(F_in):
        if pin[j]:                               # pruned input feature -> 0
            P.append(f"    wire signed [{prod_bits - 1}:0] prod{j} = "
                     f"{prod_bits}'sd0;  // pruned (int+frac<=0)")
        else:
            P.append(f"    wire signed [{prod_bits - 1}:0] prod{j} = {_xe(j)} "
                     f"* $signed(wrow[{j}*{w_bits} +: {w_bits}]);")
    P.append(f"    wire signed [{acc_bits - 1}:0] acc = bias"
             + "".join(f" + prod{j}" for j in range(F_in)) + ";")
    P.append(f"    // round-half-up (variable shift, per-neuron) then clip")
    P.append(f"    wire signed [{acc_bits - 1}:0] half = (shift != 0) ? "
             f"({acc_bits}'sd1 <<< (shift - 1)) : {acc_bits}'sd0;")
    P.append(f"    wire signed [{acc_bits - 1}:0] q = (acc + half) >>> shift;")
    P.append(f"    wire signed [{acc_bits - 1}:0] c = "
             f"(q > clip_hi) ? clip_hi : ((q < clip_lo) ? clip_lo : q);")
    P.append(f"    assign y = c[{out_slot - 1}:0];")
    P.append("endmodule")

    # ---- folded top: Q PEs, weight ROM, mod-T FSM --------------------------
    L = []
    L.append(f"// folded dense: F_out={F_out} tiled Q={Q}/step over T={T} steps "
             f"(reuse {F_out}/{Q}); ROM {romw}b x {F_out}")
    L.append(f"module {name} (")
    L.append("    input  wire                       clk,")
    L.append("    input  wire                       rst,")
    L.append("    input  wire                       start,")
    L.append(f"    input  wire [{F_in * x_bits - 1}:0] x_in,")
    L.append(f"    output reg  [{F_out * out_slot - 1}:0] y_out,")
    L.append("    output reg                        done")
    L.append(");")
    L.append(f"    localparam integer Q = {Q};")
    L.append(f"    localparam integer FO = {F_out};")
    L.append(f"    localparam integer T = {T};")
    L.append(f"    localparam integer OUT = {out_slot};")
    L.append(f"    reg  [{sb - 1}:0] step;")
    L.append("    reg          busy;")
    L.append("")
    L.append(f"    // weight ROM word i = {{clip_hi,clip_lo,shift,bias,wrow}} for neuron i")
    L.append(f"    reg [{romw - 1}:0] wrom [0:{F_out - 1}];")
    L.append(f"    initial $readmemh(\"{mem}\", wrom);")
    L.append("")
    L.append("    // Q physical MAC lanes, addressed step*Q + gi")
    L.append(f"    wire [{out_slot - 1}:0] pe_y [0:{Q - 1}];")
    L.append("    genvar gi;")
    L.append("    generate for (gi=0; gi<Q; gi=gi+1) begin : pes")
    L.append(f"        wire [{addr_bits - 1}:0] addr = step*Q + gi;")
    L.append(f"        wire [{romw - 1}:0] word = (step*Q + gi < FO) ? "
             f"wrom[addr] : {romw}'b0;")
    L.append(f"        {name}_pe u_pe (.x_in(x_in),")
    L.append(f"            .wrow(word[{rom_wbits - 1}:0]),")
    L.append(f"            .bias(word[{OFF_B + acc_bits - 1}:{OFF_B}]),")
    L.append(f"            .shift(word[{OFF_S + sw - 1}:{OFF_S}]),")
    L.append(f"            .clip_lo(word[{OFF_LO + acc_bits - 1}:{OFF_LO}]),")
    L.append(f"            .clip_hi(word[{OFF_HI + acc_bits - 1}:{OFF_HI}]),")
    L.append(f"            .y(pe_y[gi]));")
    L.append("    end endgenerate")
    L.append("")
    L.append("    integer p;")
    L.append("    always @(posedge clk) begin")
    L.append("        if (rst) begin")
    L.append("            step <= 0; busy <= 1'b0; done <= 1'b0; y_out <= 0;")
    L.append("        end else begin")
    L.append("            done <= 1'b0;")
    L.append("            if (start) begin")
    L.append("                step <= 0; busy <= 1'b1;")
    L.append("            end else if (busy) begin")
    L.append("                for (p=0; p<Q; p=p+1) begin")
    L.append("                    if (step*Q + p < FO)")
    L.append("                        y_out[(step*Q + p)*OUT +: OUT] <= pe_y[p];")
    L.append("                end")
    L.append("                if (step == T-1) begin")
    L.append("                    busy <= 1'b0; done <= 1'b1;")
    L.append("                end else begin")
    L.append("                    step <= step + 1'b1;")
    L.append("                end")
    L.append("            end")
    L.append("        end")
    L.append("    end")
    L.append("endmodule")

    verilog = "\n".join(P) + "\n\n" + "\n".join(L) + "\n"

    # ---- weight + requant memfile ($readmemh hex, one word per neuron) -----
    hexdigits = (romw + 3) // 4
    lines = []
    for i in range(F_out):
        of, lo, hi = per[i]
        packed = 0
        for j in range(F_in):
            packed |= _twos(W[i][j], w_bits) << (j * w_bits)
        word = (packed
                | (_twos(bal[i], acc_bits) << OFF_B)
                | (_twos(shifts[i], sw) << OFF_S)
                | (_twos(lo, acc_bits) << OFF_LO)
                | (_twos(hi, acc_bits) << OFF_HI))
        lines.append(format(word, f"0{hexdigits}x"))
    memcontent = "\n".join(lines) + "\n"

    return FoldedDense(name=name, verilog=verilog, memfiles={mem: memcontent},
                       F_in=F_in, F_out=F_out, Q=Q, T=T, x_bits=x_bits,
                       out_bits=out_slot, rom_word_bits=romw, acc_bits=acc_bits)


# ---------- multi-layer sequenced tiled chain -------------------------------

@dataclass(frozen=True)
class FoldedDenseChain:
    """A sequence of neuron-tiled dense layers wired start->done."""
    name: str
    verilog: str
    memfiles: dict[str, str]
    F_in: int
    x_bits: int
    F_out: int
    out_bits: int
    latency: int                  # upper-bound cycles from start to done


def chain_oracle(x, layers, *, x_frac=None, x_signed=True, in_kif0=None):
    """Numpy reference for a chain of dense layers — layer L's output grid IS
    layer L+1's input grid. Each layer dict carries W, b, w_frac, b_frac, and its
    output grid (out_bits/out_frac/out_signed, or per-feature out_kif). The first
    layer's input is uniform (`x_frac`,`x_signed`) or per-feature (`in_kif0`)."""
    cur, cf, cs, kif = list(x), x_frac, x_signed, in_kif0
    for spec in layers:
        cur = dense_oracle(cur, spec["W"], spec["b"], x_frac=cf, x_signed=cs,
                           in_kif=kif, w_frac=spec["w_frac"], b_frac=spec["b_frac"],
                           out_kif=spec.get("out_kif"),
                           out_bits=spec.get("out_bits"),
                           out_frac=spec.get("out_frac"),
                           out_signed=spec.get("out_signed", True))
        kif = spec.get("out_kif")               # this layer's out grid = next in grid
        cf, cs = spec.get("out_frac"), spec.get("out_signed", True)
    return cur


def emit_folded_dense_chain(name: str, layers: list[dict], *, x_bits: int,
                            x_frac: int | None = None, x_signed: bool = True,
                            in_kif0=None) -> FoldedDenseChain:
    """Emit a chain of neuron-tiled dense layers, sequenced by start->done.

    `layers[L]` = {W, b, w_frac, b_frac, Q, and an output grid: uniform
    out_bits/out_frac/out_signed or per-feature out_kif}. Layer L's output grid
    IS layer L+1's input grid — the inter-layer edge — so no extra requant
    module: each tiled layer's own per-neuron requant does the edge (and, for a
    ReLU layer, an unsigned output grid's clip_lo=0 subsumes the ReLU). Layer
    L+1's `start` is layer L's `done` pulse; its `x_in` is layer L's held `y_out`
    reg. The first layer's input is uniform (`x_bits`,`x_frac`,`x_signed`) or
    per-feature (`in_kif0`, slot width `x_bits`). Layers may fold at DIFFERENT Q
    each; the chain is fold-invariant in every layer independently.
    """
    assert layers, "empty chain"
    mods, memfiles, subs = [], {}, []
    prev = {"x_bits": x_bits, "x_frac": x_frac, "x_signed": x_signed,
            "in_kif": in_kif0}
    latency = 0
    for i, spec in enumerate(layers):
        fd = emit_folded_dense(
            f"{name}_l{i}", spec["W"], spec["b"], x_bits=prev["x_bits"],
            x_frac=prev["x_frac"], x_signed=prev["x_signed"],
            in_kif=prev["in_kif"], w_frac=spec["w_frac"], b_frac=spec["b_frac"],
            Q=spec["Q"], out_kif=spec.get("out_kif"),
            out_bits=spec.get("out_bits"), out_frac=spec.get("out_frac"),
            out_signed=spec.get("out_signed", True))
        mods.append(fd.verilog); memfiles.update(fd.memfiles); subs.append(fd)
        latency += 1 + fd.T                    # arm + T processing cycles
        prev = {"x_bits": fd.out_bits, "x_frac": spec.get("out_frac"),
                "x_signed": spec.get("out_signed", True),
                "in_kif": spec.get("out_kif")}   # this out grid = next in grid

    F_in0, last = subs[0].F_in, subs[-1]
    W = [f"// folded dense chain {name}: {len(layers)} tiled layers, start->done",
         f"module {name} (",
         "    input  wire clk, input wire rst, input wire start,",
         f"    input  wire [{F_in0 * x_bits - 1}:0] x_in,",
         f"    output wire [{last.F_out * last.out_bits - 1}:0] y_out,",
         "    output wire done", ");"]
    sig, strt = "x_in", "start"
    for i, fd in enumerate(subs):
        W.append(f"    wire [{fd.F_out * fd.out_bits - 1}:0] a{i}; wire d{i};")
        W.append(f"    {fd.name} u{i} (.clk(clk), .rst(rst), .start({strt}), "
                 f".x_in({sig}), .y_out(a{i}), .done(d{i}));")
        sig, strt = f"a{i}", f"d{i}"
    W.append(f"    assign y_out = a{len(subs) - 1};")
    W.append(f"    assign done = d{len(subs) - 1};")
    W.append("endmodule")

    verilog = "\n\n".join(mods) + "\n\n" + "\n".join(W) + "\n"
    return FoldedDenseChain(name=name, verilog=verilog, memfiles=memfiles,
                            F_in=F_in0, x_bits=x_bits, F_out=last.F_out,
                            out_bits=last.out_bits, latency=latency + 2)
