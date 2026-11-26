"""
Folded sequential RTL emit (Stage 7-fold).

Emits the folded datapath the rest of the fold stack has, until now, only
*costed*: P physical processing elements reused over T temporal steps, driven by
a mod-T FSM, with holding registers collecting the N = P*T lane results. The
structure and its control come entirely from the binding report
(`fold_bind.py`) — this module is a mechanical Verilog writer over that
realisation, which is the point: the fold policy now produces real hardware, not
an estimate.

Module boundary. Each physical lane is one instance of a `pe` module with a
fixed scalar interface (`x` -> `y`, both `signed [W-1:0]`). In the full stack
that `pe` is the Alkaid-emitted, DA-optimised per-lane kernel (real constants,
real widths, CMVM) — the synthesizable single-lane design Alkaid already
produces (`arch_to_alkaid.py`). Here `emit_pe_affine` writes a small, explicit
stand-in so the folding machinery — muxing, sequencing, register holding, FSM —
can be simulated bit-exact on its own, independent of the kernel's arithmetic
(which the unfolded chain already proves). Swapping the kernel does not touch the
wrapper.

What is verified here (see tests/test_fold_emit.py): the folded module streams P
lanes/cycle for T cycles and yields N results identical to applying the PE to all
N lanes at once — i.e. folding changes area/latency, never the function.
"""
from __future__ import annotations

from dataclasses import dataclass

from optimisation.bind import ControlFSM, LaneAssignment


@dataclass(frozen=True)
class FieldSpec:
    """One packed output field of the per-lane kernel word.

    The lane wrapper treats kernel outputs as opaque words; a *reduction*
    cannot — summing needs each field's position, width, and signedness.
    `acc_bits` sizes the accumulator register (defaults to width + clog2(N)
    at the call site for an exact sum).
    """
    offset: int
    width: int
    signed: bool
    acc_bits: int


@dataclass(frozen=True)
class FoldedRegion:
    """Emitted Verilog for one folded compute region + its parameters.

    `kernel_latency` is the per-lane kernel's pipeline depth L in cycles
    (0 = combinational): the wrapper issues one fold step per cycle either
    way; with L > 0 results retire L cycles after issue and `done` comes at
    T + L cycles instead of T (never T*(L+1) — the issue side does not stall).
    """
    name: str
    verilog: str
    N: int
    P: int
    T: int
    in_bits: int
    out_bits: int
    pe_module: str
    kernel_latency: int = 0


# ---------- per-lane kernel (stand-in for the Alkaid kernel) ----------------

def emit_pe_affine(module: str, width: int, mul: int, add: int) -> str:
    """A tiny explicit per-lane kernel: y = mul*x + add, wrapped to `width`.

    Placeholder for the Alkaid-emitted DA kernel; identical scalar interface
    (`x` -> `y`), so the folded wrapper is agnostic to which one is instanced.
    Two's-complement wrap (no saturation) so the Python reference can match it
    exactly with a modular reduction.
    """
    return (
        f"// per-lane kernel (stand-in for Alkaid DA kernel): y = {mul}*x + {add}\n"
        f"module {module} #(parameter W={width}) (\n"
        f"    input  wire signed [W-1:0] x,\n"
        f"    output wire signed [W-1:0] y\n"
        f");\n"
        f"    assign y = ($signed({mul}) * x) + $signed({add});\n"
        f"endmodule\n"
    )


def emit_pe_affine_pipelined(module: str, width: int, mul: int, add: int,
                             latency: int) -> str:
    """The affine stand-in kernel with `latency` register stages.

    Same function as `emit_pe_affine`; input presented during cycle c yields
    the output during cycle c+latency — the timing contract of an
    Alkaid-pipelined kernel (its `metadata.json` `latency`). Stage 0 registers
    the computed value, later stages are a shift chain, so the *value* pipeline
    is exactly `latency` deep. Placeholder for the real pipelined DA kernel:
    it lets the latency-aware fold wrapper be simulated bit-exact on its own.
    """
    assert latency >= 1, "use emit_pe_affine for a combinational kernel"
    L = [f"// pipelined per-lane kernel stand-in: y = {mul}*x + {add}, "
         f"latency {latency}",
         f"module {module} #(parameter W={width}) (",
         "    input  wire                clk,",
         "    input  wire signed [W-1:0] x,",
         f"    output wire signed [W-1:0] y",
         ");"]
    for s in range(latency):
        L.append(f"    reg signed [W-1:0] r{s};")
    L.append("    always @(posedge clk) begin")
    L.append(f"        r0 <= ($signed({mul}) * x) + $signed({add});")
    for s in range(1, latency):
        L.append(f"        r{s} <= r{s - 1};")
    L.append("    end")
    L.append(f"    assign y = r{latency - 1};")
    L.append("endmodule")
    return "\n".join(L) + "\n"


# ---------- folded wrapper ---------------------------------------------------

def emit_folded_region(la: LaneAssignment, fsm: ControlFSM, *,
                       in_bits: int, out_bits: int, kernel_module: str = "pe",
                       kernel_in_port: str = "x", kernel_out_port: str = "y",
                       kernel_params: dict | None = None,
                       kernel_latency: int = 0, kernel_clk_port: str = "clk",
                       name: str | None = None) -> FoldedRegion:
    """Emit a folded region: P `kernel_module` instances reused over T steps.

    Each physical lane is one instance of `kernel_module`, a *combinational*
    per-lane kernel with an `in_bits`-wide input port (`kernel_in_port`) and an
    `out_bits`-wide output port (`kernel_out_port`). This is deliberately the
    interface Alkaid's emitted per-lane kernel exposes (`model_inp`/`model_out`
    packed buses); pass those port names to instance the real DA kernel, or the
    scalar stub's `x`/`y`.

    Interface:
      clk, rst                          — synchronous, active-high reset
      start                             — arm pulse; processing begins the NEXT
                                          cycle and runs for T cycles
      x_in  [P*in_bits-1:0]             — this step's P input lanes (lane p in
                                          bits [p*in_bits +: in_bits]); caller
                                          presents block s on the s-th processing
                                          cycle (the s-th cycle after `start`)
      y_out [N*out_bits-1:0]            — all N results (logical lane k in bits
                                          [k*out_bits +: out_bits]), valid on done
      done                             — high the cycle the last block is latched

    The lane->step map is `la.slots` (cyclic block: step s writes results for
    logical lanes s*P .. s*P+P-1); the step counter width is `fsm.state_bits`.
    `start` arms rather than processes so the counter holds the correct current
    step on every processing cycle (no read-before-nonblocking-update hazard).

    `kernel_latency` L > 0 instances a PIPELINED kernel (extra `kernel_clk_port`
    tied to clk; input during cycle c -> output during cycle c+L). The issue
    side is unchanged — the caller still presents block s on the s-th
    processing cycle, one per cycle (II=1) — but write-back runs off an L-deep
    delayed (valid, step) pipe, so step s's results latch at cycle s+L and
    `done` comes after T+L cycles, not T*(L+1). With L=0 the emitted text is
    identical to before this parameter existed.
    """
    N, P, T = la.parallelism_N, la.lanes_P, la.temporal_steps_T
    name = name or f"folded_{la.op_type.lower()}_{la.source_vertex}"
    sb = max(fsm.state_bits, 1)   # need >=1 bit to hold a counter even at T==1
    KL = int(kernel_latency)
    assert KL >= 0, f"kernel_latency must be >= 0, got {KL}"
    pstr = ""
    if kernel_params:
        pstr = " #(" + ", ".join(f".{k}({v})" for k, v in kernel_params.items()) + ")"

    L = []
    L.append(f"// folded region: {la.op_type} N={N} P={P} T={T} "
             f"(pad={la.pad_lanes}); {P} PE reuse over {T} steps"
             + (f"; pipelined kernel L={KL} (retire lags issue)" if KL else ""))
    L.append(f"module {name} (")
    L.append("    input  wire                       clk,")
    L.append("    input  wire                       rst,")
    L.append("    input  wire                       start,")
    L.append(f"    input  wire [{P * in_bits - 1}:0]  x_in,")
    L.append(f"    output reg  [{N * out_bits - 1}:0] y_out,")
    L.append("    output reg                        done")
    L.append(");")
    L.append(f"    localparam integer P = {P};")
    L.append(f"    localparam integer N = {N};")
    L.append(f"    localparam integer T = {T};")
    L.append(f"    localparam integer IN = {in_bits};")
    L.append(f"    localparam integer OUT = {out_bits};")
    L.append(f"    reg  [{sb - 1}:0] step;")
    L.append("    reg          busy;")
    if KL:
        L.append(f"    // retire pipe: issue step/valid delayed L={KL} cycles")
        L.append(f"    reg  [{KL - 1}:0] vld_pipe;")
        L.append(f"    reg  [{KL * sb - 1}:0] step_pipe;")
        L.append(f"    wire wvld = vld_pipe[{KL - 1}];")
        L.append(f"    wire [{sb - 1}:0] wstep = step_pipe[{(KL - 1) * sb} +: {sb}];")
    L.append("")
    L.append("    // P physical lanes: one kernel instance each")
    L.append("    wire [IN-1:0]  pe_x [0:P-1];")
    L.append("    wire [OUT-1:0] pe_y [0:P-1];")
    L.append("    genvar gi;")
    L.append("    generate for (gi=0; gi<P; gi=gi+1) begin : lanes")
    L.append("        assign pe_x[gi] = x_in[gi*IN +: IN];")
    clk_conn = f".{kernel_clk_port}(clk), " if KL else ""
    L.append(f"        {kernel_module}{pstr} u_pe "
             f"({clk_conn}.{kernel_in_port}(pe_x[gi]), .{kernel_out_port}(pe_y[gi]));")
    L.append("    end endgenerate")
    L.append("")
    L.append("    integer p;")
    L.append("    always @(posedge clk) begin")
    L.append("        if (rst) begin")
    if KL:
        L.append("            step <= 0; busy <= 1'b0; done <= 1'b0; y_out <= 0;")
        L.append("            vld_pipe <= 0; step_pipe <= 0;")
    else:
        L.append("            step <= 0; busy <= 1'b0; done <= 1'b0; y_out <= 0;")
    L.append("        end else begin")
    L.append("            done <= 1'b0;")
    if KL:
        # issue side: unchanged cadence (one step per cycle, II=1); the pipe
        # records which issue was in flight so retire knows its step.
        if KL == 1:
            L.append("            vld_pipe <= busy;")
            L.append("            step_pipe <= step;")
        else:
            L.append(f"            vld_pipe <= {{vld_pipe[{KL - 2}:0], busy}};")
            L.append(f"            step_pipe <= {{step_pipe[{(KL - 1) * sb - 1}:0], step}};")
        L.append("            if (start) begin")
        L.append("                // arm: next cycle is processing step 0")
        L.append("                step <= 0; busy <= 1'b1;")
        L.append("            end else if (busy) begin")
        L.append("                if (step == T-1) busy <= 1'b0;")
        L.append("                else step <= step + 1'b1;")
        L.append("            end")
        L.append("            // retire side: step wstep's kernel outputs arrive now")
        L.append("            if (wvld) begin")
        L.append("                for (p=0; p<P; p=p+1) begin")
        L.append("                    if (wstep*P + p < N)")
        L.append("                        y_out[(wstep*P + p)*OUT +: OUT] <= pe_y[p];")
        L.append("                end")
        L.append("                if (wstep == T-1) done <= 1'b1;")
        L.append("            end")
    else:
        L.append("            if (start) begin")
        L.append("                // arm: next cycle is processing step 0")
        L.append("                step <= 0; busy <= 1'b1;")
        L.append("            end else if (busy) begin")
        L.append("                // process the current step: latch this cycle's P")
        L.append("                // kernel outputs into their logical-lane result slots")
        L.append("                for (p=0; p<P; p=p+1) begin")
        L.append("                    if (step*P + p < N)")
        L.append("                        y_out[(step*P + p)*OUT +: OUT] <= pe_y[p];")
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

    return FoldedRegion(name=name, verilog="\n".join(L) + "\n",
                        N=N, P=P, T=T, in_bits=in_bits, out_bits=out_bits,
                        pe_module=kernel_module, kernel_latency=KL)


# ---------- folded reduction (the fold-group boundary) ----------------------

def emit_folded_reduce(la: LaneAssignment, fsm: ControlFSM, *,
                       in_bits: int, out_bits: int, fields: list[FieldSpec],
                       kernel_module: str = "pe",
                       kernel_in_port: str = "x", kernel_out_port: str = "y",
                       kernel_params: dict | None = None, bcast_bits: int = 0,
                       kernel_latency: int = 0, kernel_clk_port: str = "clk",
                       name: str | None = None) -> FoldedRegion:
    """Emit a folded region that REDUCES (sums) across the fold axis.

    Realises the fold-boundary the scheduler models as `temporal_accumulator`
    tasks and the binding report types as the `accumulator` port kind: the N
    lane results never materialise individually — each step the P kernel
    outputs are summed spatially (per packed output field, padding lanes
    masked to zero), and a per-field accumulator register adds the step sum
    over the T temporal steps. This is the fold annotation's `hybrid` reduce_mode
    (spatial across P, temporal across T); P=N degenerates to pure spatial,
    P=1 to pure temporal_accumulate.

    Interface: as emit_folded_region, except the output is
      acc_out [sum(f.acc_bits)-1:0] — field f's running sum in bits
                                      [sum(acc_bits[:f]) +: acc_bits[f]],
                                      valid when `done`.
    Accumulation wraps in acc_bits (two's complement, no saturation).

    `kernel_latency` L > 0: pipelined kernels (as emit_folded_region) — the
    spatial psum tree then sees step s's outputs at cycle s+L, so the padding
    mask and the temporal accumulate run off the delayed (valid, step) pipe;
    the accumulator is the fold boundary's one feedback structure and simply
    adds delayed retirements. `done` after T+L cycles. L=0 emits identical
    text to before this parameter existed.
    """
    N, P, T = la.parallelism_N, la.lanes_P, la.temporal_steps_T
    name = name or f"folded_reduce_{la.source_vertex}"
    sb = max(fsm.state_bits, 1)
    KL = int(kernel_latency)
    assert KL >= 0, f"kernel_latency must be >= 0, got {KL}"
    pstr = ""
    if kernel_params:
        pstr = " #(" + ", ".join(f".{k}({v})" for k, v in kernel_params.items()) + ")"
    acc_total = sum(f.acc_bits for f in fields)

    L = []
    L.append(f"// folded reduce: {la.op_type} N={N} P={P} T={T} "
             f"(pad={la.pad_lanes}); spatial sum over {P} lanes x "
             f"temporal accumulate over {T} steps, {len(fields)} field(s)"
             + (f"; pipelined kernel L={KL} (retire lags issue)" if KL else ""))
    L.append(f"module {name} (")
    L.append("    input  wire                       clk,")
    L.append("    input  wire                       rst,")
    L.append("    input  wire                       start,")
    L.append(f"    input  wire [{P * in_bits - 1}:0]  x_in,")
    if bcast_bits:
        L.append(f"    input  wire [{bcast_bits - 1}:0]  bcast_in,")
    L.append(f"    output wire [{acc_total - 1}:0] acc_out,")
    L.append("    output reg                        done")
    L.append(");")
    L.append(f"    localparam integer P = {P};")
    L.append(f"    localparam integer N = {N};")
    L.append(f"    localparam integer T = {T};")
    L.append(f"    localparam integer IN = {in_bits};")
    L.append(f"    reg  [{sb - 1}:0] step;")
    L.append("    reg          busy;")
    if KL:
        L.append(f"    // retire pipe: issue step/valid delayed L={KL} cycles")
        L.append(f"    reg  [{KL - 1}:0] vld_pipe;")
        L.append(f"    reg  [{KL * sb - 1}:0] step_pipe;")
        L.append(f"    wire wvld = vld_pipe[{KL - 1}];")
        L.append(f"    wire [{sb - 1}:0] wstep = step_pipe[{(KL - 1) * sb} +: {sb}];")
    L.append("")
    L.append("    // P physical lanes: one kernel instance each")
    kin = in_bits + bcast_bits          # kernel model_inp = per-lane | broadcast
    L.append(f"    wire [{kin - 1}:0]  pe_x [0:P-1];")
    L.append(f"    wire [{out_bits - 1}:0] pe_y [0:P-1];")
    L.append("    genvar gi;")
    L.append("    generate for (gi=0; gi<P; gi=gi+1) begin : lanes")
    if bcast_bits:
        # broadcast value occupies the high input bits, identical in every lane;
        # the per-lane streamed slice occupies the low bits
        L.append("        assign pe_x[gi] = {bcast_in, x_in[gi*IN +: IN]};")
    else:
        L.append("        assign pe_x[gi] = x_in[gi*IN +: IN];")
    clk_conn = f".{kernel_clk_port}(clk), " if KL else ""
    L.append(f"        {kernel_module}{pstr} u_pe "
             f"({clk_conn}.{kernel_in_port}(pe_x[gi]), .{kernel_out_port}(pe_y[gi]));")
    L.append("    end endgenerate")
    L.append("")
    off = 0
    for f_i, f in enumerate(fields):
        A = f.acc_bits
        L.append(f"    // field {f_i}: kernel word [{f.offset + f.width - 1}:{f.offset}], "
                 f"{'signed' if f.signed else 'unsigned'}, acc {A} bits")
        L.append(f"    wire signed [{A - 1}:0] f{f_i}_lane [0:P-1];")
        L.append(f"    wire signed [{A - 1}:0] f{f_i}_psum [0:P];")
        L.append(f"    assign f{f_i}_psum[0] = {A}'sd0;")
        L.append(f"    generate for (gi=0; gi<P; gi=gi+1) begin : red_f{f_i}")
        ext_src = f"pe_y[gi][{f.offset + f.width - 1}:{f.offset}]"
        if f.signed:
            pad = f"{{{A - f.width}{{{ext_src}[{f.width - 1}]}}}}" \
                if A > f.width else ""
            ext = f"{{{pad}, {ext_src}}}" if pad else ext_src
        else:
            ext = f"{{{{{A - f.width}{{1'b0}}}}, {ext_src}}}" if A > f.width else ext_src
        L.append("        // mask padding lanes (only possible on the final step)")
        mstep = "wstep" if KL else "step"    # mask the step whose outputs arrive
        L.append(f"        assign f{f_i}_lane[gi] = ({mstep}*P + gi < N) ? "
                 f"$signed({ext}) : {A}'sd0;")
        L.append(f"        assign f{f_i}_psum[gi+1] = f{f_i}_psum[gi] + f{f_i}_lane[gi];")
        L.append("    end endgenerate")
        L.append(f"    reg signed [{A - 1}:0] f{f_i}_acc;")
        L.append(f"    assign acc_out[{off + A - 1}:{off}] = f{f_i}_acc;")
        L.append("")
        off += A
    L.append("    always @(posedge clk) begin")
    L.append("        if (rst) begin")
    L.append("            step <= 0; busy <= 1'b0; done <= 1'b0;")
    if KL:
        L.append("            vld_pipe <= 0; step_pipe <= 0;")
    for f_i, f in enumerate(fields):
        L.append(f"            f{f_i}_acc <= 0;")
    L.append("        end else begin")
    L.append("            done <= 1'b0;")
    if KL:
        if KL == 1:
            L.append("            vld_pipe <= busy;")
            L.append("            step_pipe <= step;")
        else:
            L.append(f"            vld_pipe <= {{vld_pipe[{KL - 2}:0], busy}};")
            L.append(f"            step_pipe <= {{step_pipe[{(KL - 1) * sb - 1}:0], step}};")
        L.append("            if (start) begin")
        L.append("                // arm: next cycle is processing step 0")
        L.append("                step <= 0; busy <= 1'b1;")
        for f_i, f in enumerate(fields):
            L.append(f"                f{f_i}_acc <= 0;")
        L.append("            end else if (busy) begin")
        L.append("                if (step == T-1) busy <= 1'b0;")
        L.append("                else step <= step + 1'b1;")
        L.append("            end")
        L.append("            // retire side: step wstep's spatial sum arrives now")
        L.append("            if (wvld) begin")
        for f_i, f in enumerate(fields):
            L.append(f"                f{f_i}_acc <= f{f_i}_acc + f{f_i}_psum[P];")
        L.append("                if (wstep == T-1) done <= 1'b1;")
        L.append("            end")
    else:
        L.append("            if (start) begin")
        L.append("                // arm: next cycle is processing step 0")
        L.append("                step <= 0; busy <= 1'b1;")
        for f_i, f in enumerate(fields):
            L.append(f"                f{f_i}_acc <= 0;")
        L.append("            end else if (busy) begin")
        L.append("                // add this step's spatial sum into the running total")
        for f_i, f in enumerate(fields):
            L.append(f"                f{f_i}_acc <= f{f_i}_acc + f{f_i}_psum[P];")
        L.append("                if (step == T-1) begin")
        L.append("                    busy <= 1'b0; done <= 1'b1;")
        L.append("                end else begin")
        L.append("                    step <= step + 1'b1;")
        L.append("                end")
        L.append("            end")
    L.append("        end")
    L.append("    end")
    L.append("endmodule")

    return FoldedRegion(name=name, verilog="\n".join(L) + "\n",
                        N=N, P=P, T=T, in_bits=in_bits, out_bits=acc_total,
                        pe_module=kernel_module, kernel_latency=KL)


# ---------- multi-region composition (head fold -> boundary -> tail) --------

@dataclass(frozen=True)
class BoundaryPort:
    """Wiring of one reduced field across the fold boundary into the tail.

    The head accumulator holds field f in acc_out[acc_offset +: acc_bits], in
    the head kernel's *effective* output units (qint.step * 2^out_shift). The
    tail kernel expects its input k at model_inp[tail_offset +: tail_width] in
    its own input units. `shift` is the right-shift converting head units to
    tail units (a truncating bit drop, ALIR's quantize semantics for the
    unsigned post-ReLU sums this v1 boundary supports); it must be >= 0, i.e.
    the tail grid is equal or coarser.
    """
    acc_offset: int
    acc_bits: int
    shift: int
    tail_offset: int
    tail_width: int


def emit_folded_model(head: FoldedRegion, *, tail_module: str,
                      tail_in_bits: int, tail_out_bits: int,
                      ports: list[BoundaryPort],
                      tail_in_port: str = "model_inp",
                      tail_out_port: str = "model_out",
                      name: str = "folded_model") -> FoldedRegion:
    """Compose a folded-reduce head with a combinational tail kernel.

    The head is an already-emitted `emit_folded_reduce` region (its module is
    instantiated by name); the tail is one combinational kernel instance fed by
    the shift-aligned accumulator fields. Because the accumulator registers
    settle on the same edge that raises `done`, the tail's combinational
    outputs are valid during the `done` cycle — no extra pipeline stage.

    This is the JEDI shape: folded per-particle kernels -> SumPool boundary ->
    dense tail, all in real RTL.
    """
    acc_total = head.out_bits
    L = []
    L.append(f"// folded model: {head.name} (N={head.N} P={head.P} T={head.T})"
             f" -> boundary align -> {tail_module}")
    L.append(f"module {name} (")
    L.append("    input  wire                       clk,")
    L.append("    input  wire                       rst,")
    L.append("    input  wire                       start,")
    L.append(f"    input  wire [{head.P * head.in_bits - 1}:0]  x_in,")
    L.append(f"    output wire [{tail_out_bits - 1}:0] y_out,")
    L.append("    output wire                       done")
    L.append(");")
    L.append(f"    wire [{acc_total - 1}:0] acc;")
    L.append(f"    {head.name} u_head (.clk(clk), .rst(rst), .start(start),")
    L.append("        .x_in(x_in), .acc_out(acc), .done(done));")
    L.append("")
    L.append("    // boundary: truncating shift from head units to tail units")
    L.append(f"    wire [{tail_in_bits - 1}:0] tail_in;")
    covered = [False] * tail_in_bits
    for p in ports:
        L.append(f"    assign tail_in[{p.tail_offset + p.tail_width - 1}:"
                 f"{p.tail_offset}] = acc[{p.acc_offset + p.shift + p.tail_width - 1}:"
                 f"{p.acc_offset + p.shift}];")
        for b in range(p.tail_offset, p.tail_offset + p.tail_width):
            covered[b] = True
    gaps = [b for b, c in enumerate(covered) if not c]
    for b in gaps:                       # never leave a tail input floating
        L.append(f"    assign tail_in[{b}] = 1'b0;")
    L.append("")
    L.append(f"    {tail_module} u_tail (.{tail_in_port}(tail_in), "
             f".{tail_out_port}(y_out));")
    L.append("endmodule")

    return FoldedRegion(name=name, verilog="\n".join(L) + "\n",
                        N=head.N, P=head.P, T=head.T,
                        in_bits=head.in_bits, out_bits=tail_out_bits,
                        pe_module=head.pe_module)


# ---------- Graphite-emitted broadcast-add (the interaction primitive) -------

@dataclass(frozen=True)
class AddField:
    """One feature of a broadcast-add: per-lane operand a and broadcast b,
    requantised to the output grid. Fixed-point: a has `a_frac` fractional bits
    (width `a_bits`, signed `a_signed`); b likewise; output z has `z_frac` /
    `z_bits`, clipped to z's range."""
    a_off: int; a_bits: int; a_frac: int; a_signed: bool
    b_off: int; b_bits: int; b_frac: int; b_signed: bool
    z_off: int; z_bits: int; z_frac: int; z_signed: bool


def emit_bcast_add(name: str, fields: list[AddField], *, round_half_up: bool = True) -> str:
    """Combinational per-feature add of a streamed per-lane vector `a_in` and a
    broadcast vector `b_in`, requantised to `z_out` — the interaction block's
    broadcast-add, owned by Graphite (no Alkaid kernel, so no input-flattening).

    Each feature: align a,b to a common fractional grid, add, requantise to the
    output grid (round-half-up by default, else truncate), and clip to z's
    representable range. Matches the Op-IR Add + edge-Quantize (grid = round +
    clip) the folded design must reproduce.
    """
    a_tot = max(f.a_off + f.a_bits for f in fields)
    b_tot = max(f.b_off + f.b_bits for f in fields)
    z_tot = max(f.z_off + f.z_bits for f in fields)
    L = [f"// broadcast-add: {len(fields)} feature(s), a_in({a_tot}b) + b_in({b_tot}b) -> z_out({z_tot}b)",
         f"module {name} (",
         f"    input  wire [{a_tot - 1}:0] a_in,",
         f"    input  wire [{b_tot - 1}:0] b_in,",
         f"    output wire [{z_tot - 1}:0] z_out",
         ");"]
    for i, f in enumerate(fields):
        F = max(f.a_frac, f.b_frac)          # common fractional grid for the add
        # widen enough to hold aligned a+b without overflow, +1 for the carry,
        # plus any left-shift growth (F < z_frac) and the full output width, so
        # the final slice c[z_bits-1:0] is always in range.
        aw = f.a_bits + (F - f.a_frac)
        bw = f.b_bits + (F - f.b_frac)
        sw = max(max(aw, bw) + 2 + max(0, f.z_frac - F), f.z_bits + 1)
        def ext(sig, bits, signed, shift):
            """Sign-/zero-extend a slice to signed and left-shift onto grid F."""
            base = f"{sig}"
            if signed:
                s = f"$signed({base})"
            else:
                s = f"$signed({{1'b0, {base}}})"
            return f"({s} <<< {shift})" if shift else s
        L.append(f"    // feature {i}: common frac F={F}, out frac={f.z_frac}")
        L.append(f"    wire signed [{sw - 1}:0] sum{i} = "
                 f"{ext(f'a_in[{f.a_off + f.a_bits - 1}:{f.a_off}]', f.a_bits, f.a_signed, F - f.a_frac)}"
                 f" + "
                 f"{ext(f'b_in[{f.b_off + f.b_bits - 1}:{f.b_off}]', f.b_bits, f.b_signed, F - f.b_frac)};")
        # requantise F -> z_frac
        d = F - f.z_frac
        if d > 0:
            if round_half_up:
                L.append(f"    wire signed [{sw - 1}:0] rnd{i} = sum{i} + {sw}'sd{1 << (d - 1)};")
                shifted = f"(rnd{i} >>> {d})"
            else:
                shifted = f"(sum{i} >>> {d})"
        elif d < 0:
            shifted = f"(sum{i} <<< {-d})"
        else:
            shifted = f"sum{i}"
        # clip to z range
        zint = f.z_bits - f.z_frac - (1 if f.z_signed else 0)
        hi = (1 << (f.z_bits - (1 if f.z_signed else 0))) - 1   # max raw magnitude
        if f.z_signed:
            zhi = (1 << (f.z_bits - 1)) - 1
            zlo = -(1 << (f.z_bits - 1))
        else:
            zhi = (1 << f.z_bits) - 1
            zlo = 0
        def sconst(val):
            """Signed Verilog literal — the minus sign goes OUTSIDE the sized 'sd."""
            return f"-{sw}'sd{-val}" if val < 0 else f"{sw}'sd{val}"
        L.append(f"    wire signed [{sw - 1}:0] q{i} = {shifted};")
        L.append(f"    wire signed [{sw - 1}:0] c{i} = "
                 f"(q{i} > {sconst(zhi)}) ? {sconst(zhi)} : "
                 f"((q{i} < {sconst(zlo)}) ? {sconst(zlo)} : q{i});")
        L.append(f"    assign z_out[{f.z_off + f.z_bits - 1}:{f.z_off}] = c{i}[{f.z_bits - 1}:0];")
    L.append("endmodule")
    return "\n".join(L) + "\n"


# ---------- interaction lane (the permutation-invariant block, per particle) --

def emit_interaction_lane(name: str, *, x_bits: int, g_bits: int, mid_bits: int,
                          out_bits: int, k2_module: str, k3_module: str,
                          add_module: str, k2_params: dict | None = None,
                          k3_params: dict | None = None,
                          k2_in: str = "x", k2_out: str = "y",
                          k3_in: str = "x", k3_out: str = "y") -> str:
    """Emit one per-particle lane of the interaction block:

        pin = {global (high g_bits) | x (low x_bits)}
        e1  = k2(x)                       # e.g. fused emb0->emb1
        s   = add_module(e1, global)      # Graphite broadcast-add
        y   = k3(s)                       # e.g. emb3

    The packing ({global, x}) matches emit_folded_reduce(bcast_bits=g_bits): the
    fold wrapper feeds each lane {bcast_in, x_lane}, so P copies of this lane run
    in parallel over T steps, each adding the same broadcast global. k2/k3 are
    single-input kernels (Alkaid DA kernels in the full stack; stubs in tests),
    add_module is emit_bcast_add's module. This keeps every Alkaid kernel
    single-input (no multi-input flattening) and makes the broadcast Graphite's.
    """
    def pstr(p):
        """Verilog ``#(...)`` parameter-override string, or empty when none."""
        return (" #(" + ", ".join(f".{k}({v})" for k, v in p.items()) + ")") if p else ""
    return (
        f"// interaction lane: {k2_module} -> {add_module}(global) -> {k3_module}\n"
        f"module {name} (\n"
        f"    input  wire [{x_bits + g_bits - 1}:0] pin,\n"
        f"    output wire [{out_bits - 1}:0] y\n"
        f");\n"
        f"    wire [{x_bits - 1}:0] xl = pin[{x_bits - 1}:0];\n"
        f"    wire [{g_bits - 1}:0] gl = pin[{x_bits + g_bits - 1}:{x_bits}];\n"
        f"    wire [{mid_bits - 1}:0] e1;\n"
        f"    wire [{mid_bits - 1}:0] s;\n"
        f"    {k2_module}{pstr(k2_params)} u_k2 (.{k2_in}(xl), .{k2_out}(e1));\n"
        f"    {add_module} u_add (.a_in(e1), .b_in(gl), .z_out(s));\n"
        f"    {k3_module}{pstr(k3_params)} u_k3 (.{k3_in}(s), .{k3_out}(y));\n"
        f"endmodule\n"
    )
