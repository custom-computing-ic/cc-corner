"""FORMAL equivalence of the folded emit: folded == spatial for ALL inputs, via
SymbiYosys BMC on the actual Graphite-emitted folded RTL, across a sweep of
scenarios that includes PADDED fold factors (P_folded does not divide N).

    <heterograph-python> -m preservation.fold_equiv

Symbolic (anyconst) lane inputs make this a proof over EVERY input, not a
sampled check — it upgrades fold-invariance from "tested" to "proven". The op is
fixed-latency (the fold completes in a known number of cycles), so BMC to the
completion depth is a complete proof of the folded reduction/sequencing against
the unfolded (spatial) design. A stub affine kernel isolates the folding
machinery; the real per-lane DA kernels are tied to Keras by the unfolded chain
(verify_rtl.py) + the sampled real-kernel fold-invariance (verify_fold_scale.py).

The padded scenarios (e.g. N=3, folded P=2 -> T=2 with 1 pad lane) drive the
folded design's pad-lane mask (step*P+gi >= N -> 0) with a concrete pad value and
prove it still equals the unpadded spatial reduction — the case a divisor-only
proof (P | N, pad_lanes = 0) never reaches. Equality holds for every input
because AB-bit two's-complement addition is associative/commutative mod 2^AB.

Needs the oss-cad-suite toolchain (yosys + sby + z3): `source ~/oss-cad-suite/environment`.
(The generated miters can also be checked with stock `yosys -p 'sat -prove-asserts
-seq N'`, which needs no z3 — see the repo's fold-review notes.)
"""
from __future__ import annotations

import math
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))    # repo root
from preservation import harness as H                            # noqa: E402

W, AB = 8, 12

# (N, P_spatial, P_folded, label). The folded factor is chosen so P_folded does
# NOT divide N in the padded scenarios: that is the ONLY case in which the folded
# reduce's pad-lane mask (step*P+gi >= N -> 0) fires, so a divisor-only proof
# (the original (4,4,2)) never covers it. Equality holds for all inputs because
# AB-bit two's-complement addition is associative/commutative mod 2^AB — spatial
# and folded sum the same masked terms in a different grouping.
SCENARIOS = [
    (4, 4, 2, "no pad  (P_fo=2 | N=4)"),
    (3, 3, 2, "pad 1   (P_fo=2 ∤ N=3, T=2)"),
    (6, 6, 4, "pad 2   (P_fo=4 ∤ N=6, T=2)"),
]


def _reduce(P: int, N: int, name: str) -> str:
    """Verilog for a fold-P folded reduce over N lanes of the affine stub kernel."""
    from optimisation.bind import ControlFSM, LaneAssignment, _lane_slots, _sel_bits
    from optimisation.emit import FieldSpec, emit_folded_reduce
    T = math.ceil(N / P)
    la = LaneAssignment("r", 0, "MatMul", P, T, N, _lane_slots(N, P, T), P * T - N)
    fsm = ControlFSM(0, T, _sel_bits(T), ("r",), {"r": tuple(range(T))})
    return emit_folded_reduce(la, fsm, in_bits=W, out_bits=W,
                              fields=[FieldSpec(0, W, True, AB)], kernel_module="k",
                              kernel_in_port="x", kernel_out_port="y",
                              kernel_params={"W": W}, name=name).verilog


def _xin_mux(sig: str, P: int, N: int) -> str:
    """Per-cycle input mux for a fold-P design: on the s-th processing cycle
    (cyc == 2+s) present lanes [s*P, s*P+P). A lane index >= N is a padding lane
    driven with the symbolic `xpad` (an anyconst), NOT zero: proving equality for
    an *arbitrary* pad value is the strongest test of the folded reduce's pad-lane
    mask (step*P+gi >= N -> 0) — it shows the masked sum is independent of pad
    content for EVERY value. (A zero pad would still exercise the mask for this
    bias-carrying stub, since kernel(0)=1 != 0 perturbs an unmasked sum; but only
    a symbolic pad also covers a zero-preserving kernel, where a zero pad is
    masked-or-not indistinguishable.)"""
    T = math.ceil(N / P)
    lines = [f"    wire [{P * W - 1}:0] {sig} ="]
    for s in range(T):
        parts = [f"x{s * P + p}" if s * P + p < N else "xpad"
                 for p in range(P - 1, -1, -1)]           # lane P-1 (MSB) .. lane 0 (LSB)
        lines.append(f"        (cyc == {2 + s}) ? {{{', '.join(parts)}}} :")
    lines.append(f"        {{{P}{{xpad}}}};")
    return "\n".join(lines)


def _miter(N: int, P_sp: int, P_fo: int) -> str:
    """Verilog miter asserting the spatial and folded accumulators are equal
    once both have settled, over symbolic (anyconst) lane + pad inputs."""
    max_t = max(math.ceil(N / P_sp), math.ceil(N / P_fo))
    anyc = "\n".join(f"    (* anyconst *) wire signed [{W - 1}:0] x{i};" for i in range(N))
    anyc += f"\n    (* anyconst *) wire [{W - 1}:0] xpad;   // arbitrary padding-lane content"
    return f"""
module miter (input clk);
{anyc}
    reg [3:0] cyc = 0;
    always @(posedge clk) cyc <= (cyc == 4'd15) ? 4'd15 : cyc + 4'd1;
    wire rst = (cyc == 0);
    wire start = (cyc == 1);
{_xin_mux('sp_x', P_sp, N)}
{_xin_mux('fo_x', P_fo, N)}
    wire [{AB - 1}:0] sp_acc, fo_acc; wire sp_done, fo_done;
    sp u_sp (.clk(clk), .rst(rst), .start(start), .x_in(sp_x), .acc_out(sp_acc), .done(sp_done));
    fo u_fo (.clk(clk), .rst(rst), .start(start), .x_in(fo_x), .acc_out(fo_acc), .done(fo_done));
    always @(posedge clk)
        if (cyc >= {2 + max_t})                 // both accumulators have settled
            assert (sp_acc == fo_acc);          // folded == spatial, every input
endmodule
"""


def _dut(N: int, P_sp: int, P_fo: int) -> str:
    """Full DUT: the affine PE kernel + spatial + folded reduces + the miter."""
    from optimisation.emit import emit_pe_affine
    return (emit_pe_affine("k", W, 3, 1) + "\n"
            + _reduce(P_sp, N, "sp") + "\n" + _reduce(P_fo, N, "fo") + "\n"
            + _miter(N, P_sp, P_fo))


@H.guard_main
def main(argv):
    """Run SymbiYosys BMC on each scenario (incl. padded fold factors), proving
    folded == spatial for all inputs. Returns 0 if every scenario is PROVEN,
    else 1 (2 if the formal toolchain is unavailable)."""
    H.require("sby", "yosys", "z3")
    base = H.JEDI / "out" / "fold_equiv"
    shutil.rmtree(base, ignore_errors=True); base.mkdir(parents=True)
    all_ok = True
    for N, P_sp, P_fo, label in SCENARIOS:
        work = base / f"n{N}_sp{P_sp}_fo{P_fo}"
        res = H.run_bmc(work, _dut(N, P_sp, P_fo), depth=12)
        if res.status == "TOOL_ERROR":
            raise H.EnvUnavailable(f"sby/z3 proof engine failed for {label}")
        ok = res.status == "PROVEN"
        all_ok = all_ok and ok
        verdict = "PROVEN" if ok else "FAILED"
        print(f"[{verdict}] folded(P={P_fo}) == spatial(P={P_sp}), N={N}  — {label}")
        if not ok:
            print("\n".join(res.stdout.strip().splitlines()[-6:]))
    print("\nFORMAL EQUIVALENCE (incl. padded fold factors):",
          "PROVEN for ALL inputs" if all_ok else "FAILED")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
