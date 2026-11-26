"""
FPGA fit sweep for the CNN benches: emit -> yosys synth_ecp5 -> nextpnr-ecp5.

Answers "does a graphite-compiled CNN fit on an FPGA, and at what cost?" with
real synthesis + place-and-route numbers (ECP5-85k, board-free), not Alkaid's
analytical estimate. Artifacts land in bench/fpga_fit_data/<design>/ in the
same shape as the July JEDI sweep so bench/fpga_fit.py can table them.

One methodological upgrade over the July sweep: every design is wrapped in a
FIT HARNESS (shift-register I/O, ~6 real pins) before PnR. The July runs
died at IO placement — a kilobit-wide net_in bus wants more TRELLIS_IO BELs
than the package has pins, which says nothing about whether the DATAPATH
fits. With the harness the wide buses live in fabric FFs, nextpnr places and
routes to completion, and the timing report is real. The harness adds
(in_bits + out_bits) FFs and a trivial mux — visible, and negligible next to
the datapath.

Usage (heterograph env):
    python bench/cnn_fpga_sweep.py emit     # emit all designs (alkaid bridge)
    python bench/cnn_fpga_sweep.py synth    # yosys + nextpnr, 3-way parallel
    python bench/cnn_fpga_sweep.py table    # print summary from artifacts
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import preservation.harness as H
from fpga_fit import pnr_outcome        # one definition of "did it route?"

OSS = Path.home() / "oss-cad-suite" / "bin"
YOSYS = str(OSS / "yosys") if (OSS / "yosys").exists() else "yosys"
NEXTPNR = str(OSS / "nextpnr-ecp5")
DATA = H.REPO / "bench" / "fpga_fit_data"

# (tag, bench dir, fold factor, DA)
DESIGNS = [
    ("cnn8x8_f1",     "cnn_digits", 1,  False),
    ("cnn8x8_f4",     "cnn_digits", 4,  False),
    ("cnn8x8_f36",    "cnn_digits", 36, False),
    ("cnn8x8_f1_da",  "cnn_digits", 1,  True),
    ("cnn8x8_f4_da",  "cnn_digits", 4,  True),
    ("cnn8x8_f36_da", "cnn_digits", 36, True),
    ("cnnops_f4_da",  "cnn_ops",    4,  True),
    ("lut8x8_f4",     "lut_digits", 4,  False),
    ("lut8x8_f4_da",  "lut_digits", 4,  True),
    # v2 = overflow-safe checkpoint (bench/cnn_digits_v2): nothing wrap-prone
    # -> no DA quarantine -> multiplierless. The fit candidates.
    ("cnn8x8v2_f4_da",  "cnn_digits_v2", 4,  True),
    ("cnn8x8v2_f36_da", "cnn_digits_v2", 36, True),
]

FIT_TOP = """\
// Fit harness: serialize the wide buses through ~6 pins so PnR measures the
// DATAPATH, not the package's pin count. Shift x in (se high), pulse start,
// wait for done, shift y out. Adds IN+OUT flops; no effect on the DUT.
module fit_top (
  input  wire clk, input wire rst, input wire start,
  input  wire si, input wire se,
  output wire so, output wire done
);
  reg [{IN}-1:0] xin;
  always @(posedge clk) if (se) xin <= {{xin[{IN}-2:0], si}};
  wire [{OUT}-1:0] y;
  reg  [{OUT}-1:0] cap;
  {TOP} u_dut (.clk(clk), .rst(rst), .start(start),
               .net_in_0(xin), .y_out(y), .done(done));
  always @(posedge clk) cap <= done ? y : (se ? {{cap[{OUT}-2:0], 1'b0}} : cap);
  assign so = cap[{OUT}-1];
endmodule
"""


def emit_designs() -> None:
    from emit.alkaid import AlkaidEmitter
    from evaluation.fold_cnn_keras import DEFAULT_BENCH  # noqa: F401 (env check)
    from ir.graph_import import (build_nn_ir_from_graph,
                                 insert_edge_quantizers, load_graph,
                                 stamp_values_on_op_consts)
    from lower.nn_to_op import LOWER_NN_TO_OP
    from optimisation.network_op import TOP, emit_folded_opnet
    from optimisation.plan import annotate_folds
    from optimisation.regions import segment_op, split_segments_at_blocks

    em = AlkaidEmitter()
    assert em.available(), "alkaid venv unavailable"
    for tag, bench, factor, da in DESIGNS:
        spec, kern = load_graph(H.BENCH / bench / "graph")
        g_nn, name_of = build_nn_ir_from_graph(spec, kern,
                                               qint_profile="learned")
        g = LOWER_NN_TO_OP.run(g_nn)
        insert_edge_quantizers(g, name_of, spec, kern)
        stamp_values_on_op_consts(g, name_of, kern)
        annotate_folds(g, factor=1)
        plan = split_segments_at_blocks(g, segment_op(g))
        ddir = DATA / tag
        shutil.rmtree(ddir, ignore_errors=True)
        (ddir / "src").mkdir(parents=True)
        meta = emit_folded_opnet(g, plan, em, ddir / "emit", factor=factor,
                                 optimize=da, cmvm=da)
        assert len(meta["net_inputs"]) == 1
        (ddir / "src" / "dut.v").write_text(meta["verilog"])
        (ddir / "src" / "fit_top.v").write_text(FIT_TOP.format(
            IN=meta["net_inputs"][0]["bits"], OUT=meta["out_bits"], TOP=TOP))
        n_mem = 0
        for _rid, rec in meta["regions"].items():
            for kf in rec["kern"]["files"]:
                md = Path(kf).parent / "memfiles"
                if md.exists():
                    for m in md.glob("*.mem"):
                        shutil.copy(m, ddir / "src" / m.name)
                        n_mem += 1
        (ddir / "design.json").write_text(json.dumps({
            "tag": tag, "bench": bench, "factor": factor, "da": bool(da),
            "in_bits": meta["net_inputs"][0]["bits"],
            "out_bits": meta["out_bits"], "memfiles": n_mem}, indent=2))
        print(f"emitted {tag}: in={meta['net_inputs'][0]['bits']}b "
              f"out={meta['out_bits']}b mem={n_mem}", flush=True)


def synth_one(tag: str) -> str:
    ddir = DATA / tag
    src = ddir / "src"
    # Alkaid's ROM template defaults to $readmemh("whatever.mem"); the
    # elaborator wants it even when no design instance uses the template —
    # same stub the Verilator harness writes (harness.py::verilate).
    (src / "whatever.mem").write_text("0\n")
    script = (
        "read_verilog dut.v fit_top.v\n"
        "hierarchy -top fit_top\n"
        # Alkaid's lookup_table forces rom_style=distributed on an async ROM,
        # which trips synth_ecp5; harmless on ROM-free designs.
        "setattr -unset rom_style\n"
        f"synth_ecp5 -top fit_top -json {ddir}/net_ecp5.json\n"
        f"tee -o {ddir}/stat_ecp5.json stat -json\n")
    (ddir / "synth_ecp5.ys").write_text(script)
    with open(ddir / "synth_ecp5.log", "w") as lg:
        r = subprocess.run([YOSYS, "-s", str(ddir / "synth_ecp5.ys")],
                           cwd=src, stdout=lg, stderr=subprocess.STDOUT)
    # ABC9 wedges on the big multiplierless DA shift-add networks (the v2
    # designs: 440k+ AND gates -> ABC9 grinds without ever emitting a netlist).
    # Same operational lesson as the JEDI sweep: retry with -noabc9 (classic
    # ABC / lattice LUT mapping) when the first pass produced no netlist.
    if r.returncode == 0 and not (ddir / "net_ecp5.json").exists():
        script_na = script.replace("synth_ecp5 -top",
                                    "synth_ecp5 -noabc9 -top")
        (ddir / "synth_ecp5.ys").write_text(script_na)
        with open(ddir / "synth_ecp5.log", "w") as lg:
            r = subprocess.run([YOSYS, "-s", str(ddir / "synth_ecp5.ys")],
                               cwd=src, stdout=lg, stderr=subprocess.STDOUT)
    if r.returncode:
        return f"{tag}: SYNTH FAIL rc={r.returncode}"
    with open(ddir / "pnr_ecp5.log", "w") as lg:
        r = subprocess.run(
            [NEXTPNR, "--85k", "--package", "CABGA381", "--freq", "100",
             "--json", str(ddir / "net_ecp5.json"), "--top", "fit_top"],
            cwd=src, stdout=lg, stderr=subprocess.STDOUT)
    return f"{tag}: {'PNR FAIL rc=%d' % r.returncode if r.returncode else 'ok'}"


def run_synth() -> None:
    with ThreadPoolExecutor(max_workers=3) as ex:
        for msg in ex.map(synth_one, [t for t, *_ in DESIGNS]):
            print(msg, flush=True)


def synth_xilinx_one(tag: str) -> str:
    """yosys synth_xilinx (7-series, DSP48E1) -> stat_xilinx.json.

    SYNTHESIS-LEVEL ONLY. There is no nextpnr-xilinx binary or chipdb on this
    machine (openXC7's prjxray-db covers XC7A200T only and its chipdb build
    OOMs), so no Xilinx design here is ever placed/routed. One run serves BOTH
    Artix-7 XC7A200T and Kintex-7 XC7K325T: both are 7-series with DSP48E1, so
    the cell counts are identical; only the device capacity differs at verdict
    time (see table_xilinx). ABC verbosity can balloon the log on the un-DA'd
    multiplier-heavy baselines, so the log is a file (truncatable); the numbers
    come from the `stat -json` sidecar, not the log.
    """
    ddir = DATA / tag
    src = ddir / "src"
    if not (src / "dut.v").exists():
        return f"{tag}: NO src/dut.v (emit first)"
    (src / "whatever.mem").write_text("0\n")   # same ROM stub as the ECP5 pass
    script = (
        "read_verilog dut.v fit_top.v\n"
        "hierarchy -top fit_top\n"
        "setattr -unset rom_style\n"
        f"synth_xilinx -family xc7 -top fit_top -flatten\n"
        f"tee -o {ddir}/stat_xilinx.json stat -json\n")
    (ddir / "synth_xilinx.ys").write_text(script)
    with open(ddir / "synth_xilinx.log", "w") as lg:
        r = subprocess.run([YOSYS, "-s", str(ddir / "synth_xilinx.ys")],
                           cwd=src, stdout=lg, stderr=subprocess.STDOUT)
    return f"{tag}: {'XIL SYNTH FAIL rc=%d' % r.returncode if r.returncode else 'ok'}"


def run_synth_xilinx() -> None:
    with ThreadPoolExecutor(max_workers=3) as ex:
        for msg in ex.map(synth_xilinx_one, [t for t, *_ in DESIGNS]):
            print(msg, flush=True)


# The three open-flow devices. ECP5 is the only one placed/routed end-to-end;
# the two Xilinx parts are synthesis-level cell-count occupancy only.
XIL_DEVICES = [
    # name, LUT6 slices (=LUT6/4), DSP48E1
    ("Artix-7 XC7A200T", 33_650, 740),
    ("Kintex-7 XC7K325T", 50_950, 840),
]


def _xil_cells(path: Path) -> dict | None:
    if not path.exists():
        return None
    txt = path.read_text()
    cells = json.loads(txt[txt.index("{"):])["design"]["num_cells_by_type"]
    lut = sum(v for k, v in cells.items() if re.fullmatch(r"LUT[1-6]", k))
    return {
        "lut6": lut,
        "carry4": cells.get("CARRY4", 0),
        "muxf8": cells.get("MUXF8", 0),
        "muxf7": cells.get("MUXF7", 0),
        "dsp48": cells.get("DSP48E1", 0),
        "ff": sum(v for k, v in cells.items()
                  if re.match(r"FD[RSCP]E?$", k)),
        "bram36": cells.get("RAMB36E1", 0),
        "bram18": cells.get("RAMB18E1", 0),
    }


def _xil_slices(c: dict) -> int:
    # 7-series slice floor: a CARRY4 pins a whole slice; else 4 LUT6/slice.
    return max(-(-c["lut6"] // 4), c["carry4"] + c["muxf8"])


def table_xilinx() -> None:
    """Report the Xilinx (synthesis-level) occupancy grid for all designs."""
    rows = []
    for tag, bench, factor, da in DESIGNS:
        c = _xil_cells(DATA / tag / "stat_xilinx.json")
        rows.append((tag, c))
    print("\n## Xilinx synth_xilinx (SYNTHESIS-LEVEL, never placed)\n")
    hdr = (f"{'design':16s} {'LUT6':>8s} {'slices':>8s} {'CARRY4':>7s} "
           f"{'DSP48':>6s} {'A200T':>18s} {'K325T':>18s}")
    print(hdr)
    out = []
    for tag, c in rows:
        if c is None:
            print(f"{tag:16s} {'--- no stat_xilinx.json ---':>50s}")
            out.append({"design": tag, "xilinx": None})
            continue
        sl = _xil_slices(c)
        verdicts = {}
        for name, cap_sl, cap_dsp in XIL_DEVICES:
            ok = sl <= cap_sl and c["dsp48"] <= cap_dsp
            pct_sl = 100 * sl / cap_sl
            pct_dsp = 100 * c["dsp48"] / cap_dsp
            verdicts[name] = dict(fit=ok, pct_slices=pct_sl, pct_dsp=pct_dsp)
        va = verdicts["Artix-7 XC7A200T"]
        vk = verdicts["Kintex-7 XC7K325T"]
        fmt = lambda v: (f"{'FIT' if v['fit'] else 'no':>3s} "
                         f"{v['pct_slices']:4.0f}%sl/{v['pct_dsp']:3.0f}%dsp")
        print(f"{tag:16s} {c['lut6']:>8} {sl:>8} {c['carry4']:>7} "
              f"{c['dsp48']:>6} {fmt(va):>18s} {fmt(vk):>18s}")
        out.append({"design": tag, "cells": c, "slices": sl,
                    "verdicts": verdicts})
    (DATA / "cnn_xilinx_summary.json").write_text(json.dumps(out, indent=2))
    print("\nSYNTHESIS-LEVEL ONLY: no Xilinx design here is placed/routed "
          "(no nextpnr-xilinx / chipdb on this machine). Slices are the "
          "optimistic floor max(ceil(LUT6/4), CARRY4+MUXF8).")


def table() -> None:
    rows = []
    for tag, bench, factor, da in DESIGNS:
        ddir = DATA / tag
        row = {"design": tag, "bench": bench, "factor": factor, "da": da}
        st = ddir / "stat_ecp5.json"
        if st.exists():
            txt = st.read_text()
            cells = json.loads(txt[txt.index("{"):])[
                "design"]["num_cells_by_type"]
            row["lut4"] = sum(v for k, v in cells.items()
                              if k in ("LUT4", "$lut"))
            row["ff"] = sum(v for k, v in cells.items()
                            if k.startswith("TRELLIS_FF") or k == "DFF")
            row["mult18"] = cells.get("MULT18X18D", 0)
            row["bram"] = cells.get("DP16KD", 0)
        log = ddir / "pnr_ecp5.log"
        if log.exists():
            t = log.read_text(errors="replace")
            m = re.findall(r"Total LUT4s:\s+(\d+)/(\d+)", t)
            if m:
                row["pnr_lut4"], row["lut_avail"] = map(int, m[-1])
            o = pnr_outcome(ddir)
            if o["fmax_mhz"] is not None:
                row["fmax_mhz"] = o["fmax_mhz"]
            row["routed"] = o["routed"]
            row["timing_met"] = o["timing_met"]
            row["pnr_status"] = o["status"]
        rows.append(row)
    (DATA / "cnn_sweep_summary.json").write_text(json.dumps(rows, indent=2))
    hdr = f"{'design':16s} {'LUT4':>7s} {'FF':>6s} {'MULT':>5s} " \
          f"{'BRAM':>5s} {'Fmax':>8s} {'P&R':>16s}"
    print(hdr)
    for r in rows:
        print(f"{r['design']:16s} {r.get('pnr_lut4', r.get('lut4', 0)):>7} "
              f"{r.get('ff', 0):>6} {r.get('mult18', 0):>5} "
              f"{r.get('bram', 0):>5} {r.get('fmax_mhz', 0):>8.1f} "
              f"{r.get('pnr_status', 'not run'):>16s}")


# ---------------------------------------------------------------------------
# Deck export: fold the ECP5 (placed) + Xilinx (synth-level) artifacts into the
# SAME row schema bench/fpga_fit.py writes to summary.json, so the graphite
# overview deck can render CNNs as another data-driven family (values from the
# sweep's own export, never hand-copied into the slide).
# ---------------------------------------------------------------------------

# (tag, family, variant label) — curated order for the deck's CNN family.
DECK_ROWS = [
    ("cnn8x8_f1",      "CNN 8×8 digits (94% acc)", "spatial (f1), no DA"),
    ("cnn8x8_f4",      "CNN 8×8 digits (94% acc)", "folded f4, no DA"),
    ("cnn8x8_f36",     "CNN 8×8 digits (94% acc)", "folded f36, no DA"),
    ("cnn8x8_f4_da",   "CNN 8×8 digits (94% acc)", "folded f4, + DA"),
    ("cnn8x8_f36_da",  "CNN 8×8 digits (94% acc)", "folded f36, + DA"),
    ("cnn8x8v2_f4_da", "CNN 8×8 digits (94% acc)", "v2 f4, DA (0 mult)"),
    ("cnn8x8v2_f36_da","CNN 8×8 digits (94% acc)", "v2 f36, DA (0 mult)"),
    ("cnnops_f4_da",   "CNN ops — same/AvgPool/LeakyReLU (92%)", "folded f4, + DA"),
    ("lut8x8_f4_da",   "CNN + LUT acts — sigmoid/tanh/softmax", "folded f4, + DA"),
]
A200T_SLICES, A200T_DSP = 33_650, 740
K325T_SLICES, K325T_DSP = 50_950, 840
ECP5_COMB, ECP5_DSP = 83_640, 156


def _ecp5_stats(ddir: Path) -> dict | None:
    st = ddir / "stat_ecp5.json"
    if not st.exists():
        return None
    txt = st.read_text()
    cells = json.loads(txt[txt.index("{"):])["design"]["num_cells_by_type"]
    lut4 = sum(v for k, v in cells.items() if k in ("LUT4", "$lut"))
    if lut4 == 0:                      # synth never completed (OOM) -> no data
        return None
    ccu = cells.get("CCU2C", 0)
    d = {"lut4": lut4, "ccu": ccu, "comb_eq": lut4 + 2 * ccu,
         "mult": cells.get("MULT18X18D", 0),
         "ff": sum(v for k, v in cells.items()
                   if k.startswith("TRELLIS_FF") or k == "DFF"),
         "packed": None, "pnr": None, "fmax": None,
         "timing_met": None, "pnr_status": None}
    o = pnr_outcome(ddir)
    if o is not None:
        d["packed"] = o["packed_comb"]
        d["fmax"] = o["fmax_mhz"]
        d["pnr"] = o["routed"]
        d["timing_met"] = o["timing_met"]
        d["pnr_status"] = o["status"]
    return d


def _xil_row(c: dict) -> dict:
    sl = _xil_slices(c)
    return {"lut": c["lut6"], "carry": c["carry4"], "muxf8": c["muxf8"],
            "slices": sl, "dsp": c["dsp48"], "inv": 0,
            "pct_a200t": round(100 * sl / A200T_SLICES, 1),
            "pct_k325t": round(100 * sl / K325T_SLICES, 1)}


def _fit(slices, dsp, cap_sl, cap_dsp):
    over = []
    if slices > cap_sl:
        over.append("slices")
    if dsp > cap_dsp:
        over.append("DSP")
    return "FITS" if not over else "no (" + "+".join(over) + ")"


def _ecp5_fit(e: dict) -> str:
    if e is None:
        return "not run"
    logic = e["packed"] if e["packed"] is not None else e["comb_eq"]
    mult = e["mult"]
    reasons = []
    if logic > ECP5_COMB:
        reasons.append(f"logic {round(100*logic/ECP5_COMB)}%")
    if mult > ECP5_DSP:
        reasons.append(f"DSP {round(100*mult/ECP5_DSP)}%")
    if e.get("pnr_status") == "placement failed":
        # nextpnr tried and could not place it: an authoritative no, whatever
        # the cell counts alone would suggest.
        return "no (" + "+".join(reasons or ["placement failed"]) + ")"
    if e.get("pnr") and not reasons:
        return f"FITS ({e['fmax']:.0f} MHz)" if e.get("fmax") else "FITS"
    return "no (" + "+".join(reasons) + ")" if reasons else "needs P&R"


def summary() -> None:
    devices = [
        {"name": "Lattice ECP5-85", "lut": ECP5_COMB, "carry": None, "dsp": ECP5_DSP},
        {"name": "Artix-7 XC7A200T", "lut": 134_600, "carry": A200T_SLICES, "dsp": A200T_DSP},
        {"name": "Kintex-7 XC7K325T", "lut": 203_800, "carry": K325T_SLICES, "dsp": K325T_DSP},
    ]
    rows = []
    for tag, family, variant in DECK_ROWS:
        ddir = DATA / tag
        e = _ecp5_stats(ddir)
        c = _xil_cells(ddir / "stat_xilinx.json")
        row = {"label": f"{family} {variant}", "model": family, "variant": variant,
               "ecp5_state": "measured" if e else "missing",
               "xil_state": "measured" if c else "missing",
               "ecp5_fit": _ecp5_fit(e)}
        if e:
            row["ecp5"] = {k: e.get(k) for k in
                           ("lut4", "ccu", "comb_eq", "mult", "ff", "packed",
                            "pnr", "fmax", "timing_met", "pnr_status")}
        if c:
            x = _xil_row(c)
            row["xil"] = x
            row["a200t_fit"] = _fit(x["slices"], x["dsp"], A200T_SLICES, A200T_DSP)
            row["k325t_fit"] = _fit(x["slices"], x["dsp"], K325T_SLICES, K325T_DSP)
        else:
            row["a200t_fit"] = row["k325t_fit"] = "not run"
        rows.append(row)
    out = {"devices": devices, "rows": rows}
    (DATA / "cnn_fit_summary.json").write_text(json.dumps(out, indent=2))
    print(f"wrote cnn_fit_summary.json ({len(rows)} rows)")
    for r in rows:
        print(f"  {r['variant']:22s} ECP5:{r['ecp5_fit']:16s} "
              f"A200T:{r['a200t_fit']:14s} K325T:{r['k325t_fit']}")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode in ("emit", "all"):
        emit_designs()
    if mode in ("synth", "all"):
        run_synth()
    if mode in ("synth_xilinx", "xil", "all"):
        run_synth_xilinx()
    if mode in ("table", "all"):
        table()
    if mode in ("table_xilinx", "xil", "all"):
        table_xilinx()
    if mode in ("summary", "all"):
        summary()
