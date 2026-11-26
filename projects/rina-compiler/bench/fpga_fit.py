#!/usr/bin/env python3
"""FPGA fit sweep — collect synthesis/P&R results for every spatial/folded pair.

Reads the per-design artifacts produced by the yosys/nextpnr runs that live
next to each design (stat_{ecp5,xilinx}.json from `stat -json`, synth logs from
the July fold sweep, pnr_ecp5.log from nextpnr-ecp5 --85k) and regenerates
bench/fpga_fit_results.md.

Method notes (also stated in the output):
- ECP5-85 logic metric: comb-equiv = LUT4 + 2*CCU2C vs 83,640; MULT18X18D vs 156.
  IMPORTANT (verified 2026-08-04): comb-equiv is NOT the packed device figure --
  it reproduces exactly nextpnr's PRE-packing "Total LUT4s" line. Packed
  TRELLIS_COMB is systematically LARGER: measured +4 COMB per carry chain
  (Linformer f4: 2,810 chains -> 108,230 pre-pack vs 119,472 packed, +10.4%,
  129% -> 143%; DA P=1: 116,920 vs 144,186, 140% -> 172%). So comb-equiv
  UNDER-predicts occupancy and a marginal ECP5 "FITS" derived from it is unsafe.
  Where a nextpnr place attempt exists its packed number is authoritative and is
  what the verdict uses; otherwise the verdict is marked approximate.
- Xilinx LUT metric excludes INV, which is fine for the no-DA designs (INV ~0)
  but NOT symmetric for DA ones: DA/CSD signed-digit recoding emits explicit
  inverters (JEDI DA p8 INV 38,366 = +23% on top of its LUT count; DA p3
  24,545 = +26%). A placer may absorb an INV into a downstream LUT INIT (free)
  or spend a LUT1 (+1); yosys leaves it undecided, so both the LUT count and a
  LUT+INV worst case are reported for DA rows.
- Xilinx: synthesis-level ONLY (yosys synth_xilinx). No Xilinx design here has
  ever been placed or routed: this machine has no nextpnr-xilinx binary and no
  Xilinx chipdb, and the openXC7 image's prjxray-db covers XC7A200T only, whose
  chipdb build OOM'd. An earlier claim in this file that "openXC7 tops out at
  XC7K325T" was unsupported and is retracted. Only ECP5-85 is targeted
  end-to-end (real nextpnr place attempts exist).
- Fit is scored on SLICES, not LUTs: see slices_needed(). A LUT% figure
  understates occupancy for these carry-heavy designs (JEDI DA P=1 is 49% of
  A200T LUTs but 67% of its slices).
- UltraScale+ entries are approximate: same LUT6 count, CARRY4/2 -> CARRY8,
  DSP48E1 count carried over. yosys mapping, NOT Vivado numbers.
- Transformer-family designs need `setattr -unset rom_style` after `hierarchy`
  (Alkaid's lookup_table forces rom_style=distributed on an async ROM, which
  yosys MEMORY_LIBMAP cannot map on either fabric; stripped, the ROMs map to
  plain LUT logic).

- NOT like-for-like across models: the JEDI-linear rows are a TRAINED checkpoint
  (3feat-perminv_p8, 66.97% acc), while the transformer/Linformer benches are
  SEEDED, not trained (bench/transformer_jsc/README.md) -- their weight values,
  hence their pruning and DA opportunity, are not representative. Compare
  spatial-vs-folded and DA-vs-no-DA WITHIN a model; do not compare LUT counts
  across models.

Usage: python3 bench/fpga_fit.py   (writes bench/fpga_fit_results.md)
"""
import json
import re
from pathlib import Path

BENCH = Path(__file__).parent
TRA = BENCH / "transformer_jsc/out"
JEDI = BENCH / "jedi_linear_official/out"
OUT = BENCH / "fpga_fit_results.md"
DATA = BENCH / "fpga_fit_data"     # results live here: gate rmtree-proof (see README)


def data(key):
    return DATA / key

ECP5 = dict(comb=83_640, dsp=156)
# name, LUT6, CARRY4 sites, DSP48E1
XC7 = [
    ("XC7A100T", 63_400, 15_850, 240),
    ("XC7A200T", 134_600, 33_650, 740),
    ("XC7K325T", 203_800, 50_950, 840),
    ("XC7K480T", 298_600, 74_650, 1_920),
    ("XC7VX690T", 433_200, 108_300, 3_600),
    ("XC7V2000T", 1_221_600, 305_400, 2_160),
]
# name, LUT6, CARRY8 sites, DSP48E2 — approximate scoring (see module docstring)
USP = [
    ("VU9P", 1_182_240, 147_780, 6_840),
    ("VU13P", 1_728_000, 216_000, 12_288),
]
A200T = XC7[1]


OPEN_FLOW_PARTS = ("XC7A200T",)   # see docstring: only part with a local prjxray-db


def slices_needed(x):
    """Optimistic slice floor for a 7-series design.

    LUT and CARRY4 budgets are NOT independent: a CARRY4 claims a whole slice and
    ties that slice's four LUT positions to the chain, and an MUXF8 likewise pins
    a slice it cannot share with a CARRY4. Every XC7 entry satisfies
    carry_sites == LUT6/4 == slices, so comparing both separately just restates
    one budget optimistically. This is still a FLOOR (it assumes carry slices'
    spare LUT positions are all usefully filled), not a Vivado packing result.
    """
    return max(-(-x["lut"] // 4), x.get("carry", 0) + x.get("muxf8", 0))


def smallest_fit(x):
    need = slices_needed(x)
    for name, l, c, d in XC7:
        if need <= c and x["dsp"] <= d:
            tag = "" if name in OPEN_FLOW_PARTS else " (Vivado-only)"
            return name + tag
    for name, l, c8, d in USP:
        if need / 2 <= c8 and x["dsp"] <= d:
            return name + " (US+ approx, Vivado-only)"
    return "NONE"


def stat_cells(path):
    d = json.loads(Path(path).read_text())
    return d["design"]["num_cells_by_type"]


TAIL_BYTES = 16 * 1024 * 1024


def log_totals(path, cells):
    """Design-wide rollup from a yosys log, read from a BOUNDED block.

    Reads only the TAIL: these logs run to gigabytes (ABC verbosity) but the
    final rollup sits within a few hundred KB of EOF.

    Two traps this guards against, both found by audit:
      1. The text after the last `=== design hierarchy ===` marker is NOT just
         the rollup -- yosys's final `stat` pass appends a `=== <top> ===`
         section headed "Local Count, excluding submodules". A last-match-wins
         scan over the open-ended tail reads THAT instead. (On these fully
         flattened designs both sections agree, so no published number was
         wrong -- but it would silently corrupt a hierarchical design.) So the
         block is terminated at the next section/pass banner and the
         "Count including submodules" header is required.
      2. A no-match parse previously returned {} which callers turned into
         all-zero counts that published as "FITS". Now returns None.
    """
    p = Path(path)
    size = p.stat().st_size
    with p.open("rb") as f:
        if size > TAIL_BYTES:
            f.seek(size - TAIL_BYTES)
        txt = f.read().decode("utf-8", errors="replace")
    idx = txt.rfind("=== design hierarchy ===")
    if idx < 0:
        return None
    body, out, seen_header = txt[idx:].splitlines()[1:], {}, False
    for line in body:
        if "Count including submodules" in line:
            seen_header = True
            continue
        if "Local Count, excluding submodules" in line:
            break                      # trailing per-module section: stop
        if re.match(r"^===", line) or re.match(r"^\d+\.[\d.]*\s", line):
            break                      # next section / pass banner
        m = re.match(r"\s+(\d+)\s+(\S+)\s*$", line)
        if m and m.group(2) in cells:
            out[m.group(2)] = int(m.group(1))
    if not seen_header or not out:
        return None
    return out


def ecp5_from(ddir, legacy_log=None):
    sj = Path(ddir) / "stat_ecp5.json"
    cells = ("LUT4", "CCU2C", "MULT18X18D", "TRELLIS_FF")
    if sj.exists():
        c = stat_cells(sj)
    elif legacy_log and Path(legacy_log).exists():
        c = log_totals(legacy_log, cells)
    else:
        return None
    # sentinel: any real ECP5 netlist has LUT4s. Absent => parse failed, and a
    # parse failure must NOT become zeros that publish as "FITS".
    if not c or "LUT4" not in c:
        return None
    return dict(lut4=c["LUT4"], ccu=c.get("CCU2C", 0),
                mult=c.get("MULT18X18D", 0), ff=c.get("TRELLIS_FF", 0),
                io=c.get("TRELLIS_IO", 0))


def xil_from(ddir, legacy_log=None):
    sj = Path(ddir) / "stat_xilinx.json"
    if sj.exists():
        c = stat_cells(sj)
    elif legacy_log and Path(legacy_log).exists():
        cells = ("LUT1", "LUT2", "LUT3", "LUT4", "LUT5", "LUT6", "CARRY4",
                 "DSP48E1", "FDRE", "FDSE", "FDCE", "FDPE", "INV",
                 "MUXF7", "MUXF8", "IBUF", "OBUF", "IOBUF", "OBUFT")
        c = log_totals(legacy_log, cells)
    else:
        return None
    if not c:
        return None
    lut = sum(v for k, v in c.items() if re.fullmatch(r"LUT[1-6]", k))
    if lut == 0:                       # sentinel: no LUTs => parse failed
        return None
    ff = sum(c.get(k, 0) for k in ("FDRE", "FDSE", "FDCE", "FDPE"))
    io = sum(c.get(k, 0) for k in ("IBUF", "OBUF", "IOBUF", "OBUFT"))
    return dict(lut=lut, carry=c.get("CARRY4", 0), dsp=c.get("DSP48E1", 0), ff=ff,
                inv=c.get("INV", 0), muxf7=c.get("MUXF7", 0),
                muxf8=c.get("MUXF8", 0), io=io)


def run_state(ddir, target):
    """'measured' | 'FAILED' | 'missing' — a crashed run must not read as idle."""
    ddir = Path(ddir)
    if (ddir / f"stat_{target}.json").exists():
        return "measured"
    for name in (f"synth_{target}.log", f"synth_{target}_noabc9.log",
                 f"synth_{target}_coarse.log"):
        if (ddir / name).exists():
            return "FAILED"
    return "missing"


def top_port_bits(ddir, target):
    """Top-module port bits — the I/O budget.

    Must come from modules[top], NOT the design aggregate, which sums every
    submodule's ports (452,669 for fold_network_da/p3) and is meaningless.
    """
    sj = Path(ddir) / f"stat_{target}.json"
    if not sj.exists():
        return None
    d = json.loads(sj.read_text())
    mods = d.get("modules", {})
    best = None
    for name, m in mods.items():
        pb = m.get("num_port_bits")
        if pb and (best is None or pb > best):
            best = pb
    return best


def packed_io(ddir):
    """Packed TRELLIS_IO from a nextpnr run (used, available).

    Not academic: the p16x16f DA P=3 place attempt died on TRELLIS_IO
    2,016/365 = 552% while logic was at 120% -- I/O, not logic, was the first
    wall. These tops expose a fully PARALLEL interface (every input and output
    bit as a pin), which is a test-harness property, not a deployment one: a
    real design sits behind a serializer. So I/O is reported, and named as the
    blocker when it is one, but the logic figure is what a deployed design
    would be judged on.
    """
    if ddir is None:
        return None
    log = Path(ddir) / "pnr_ecp5.log"
    if not log.exists():
        return None
    m = re.findall(r"TRELLIS_IO:\s+(\d+)/\s*(\d+)\s+(\d+)%",
                   log.read_text(errors="replace"))
    return (int(m[-1][0]), int(m[-1][1])) if m else None


def packed_comb(ddir):
    """Packed TRELLIS_COMB from a nextpnr run — the AUTHORITATIVE ECP5 figure."""
    log = Path(ddir) / "pnr_ecp5.log"
    if not log.exists():
        return None
    m = re.findall(r"TRELLIS_COMB:\s+(\d+)/\s*(\d+)\s+(\d+)%",
                   log.read_text(errors="replace"))
    return int(m[-1][0]) if m else None


def pnr_outcome(ddir):
    """Parse a nextpnr-ecp5 log into an explicit outcome record.

    The one subtlety worth stating: nextpnr exits NONZERO when it merely
    misses a timing constraint, printing

        ERROR: Max frequency for clock '...': 24.26 MHz (FAIL at 100.00 MHz)

    That design is placed AND routed — it is simply slower than the clock we
    asked for. Deciding "did it route?" from the presence of `ERROR` (or from
    exit status) therefore scores a routed design as a failure, which is
    exactly backwards for the designs we care most about. Routing is attested
    by "Routing complete." and by nothing else; timing is reported separately
    so a fit and a speed can be judged independently.
    """
    log = Path(ddir) / "pnr_ecp5.log"
    if not log.exists():
        return None
    txt = log.read_text(errors="replace")
    # Packing runs BEFORE placement, so these counts are printed even by a run
    # that then fails to place. They attest packing, never a fit.
    m = re.findall(r"TRELLIS_COMB:\s+(\d+)/\s*(\d+)\s+(\d+)%", txt)
    comb = (int(m[-1][0]), int(m[-1][1]), int(m[-1][2])) if m else None
    # Two distinct phrasings: out of BELs of a type, and analytic placer
    # giving up on a legal site for one cell.
    placement_failed = ("Unable to place" in txt
                        or "Unable to find legal placement" in txt)
    routed = "Routing complete." in txt
    f = re.findall(r"Max frequency for clock\s+'\S+':\s+([\d.]+)\s+MHz"
                   r"\s+\((PASS|FAIL) at\s+([\d.]+)\s+MHz\)", txt)
    if placement_failed:
        status = "placement failed"
    elif routed:
        status = "routed"
    else:
        status = "incomplete"
    return {"comb": comb, "packed_comb": comb[0] if comb else None,
            "routed": routed, "status": status,
            "fmax_mhz": float(f[-1][0]) if f else None,
            "timing_met": (f[-1][1] == "PASS") if f else None,
            "target_mhz": float(f[-1][2]) if f else None}


def pnr_verdict(ddir):
    o = pnr_outcome(ddir)
    if o is None:
        return None
    c = o["comb"]
    comb = f"{c[0]:,}/{c[1]:,} = {c[2]}% comb" if c else ""
    if o["routed"]:
        t = ""
        if o["fmax_mhz"] is not None:
            t = f", {o['fmax_mhz']:.2f} MHz"
            if o["timing_met"] is False:
                t += f" (below the {o['target_mhz']:.0f} MHz ask)"
        return f"PLACED+ROUTED ({comb}{t})"
    if o["status"] == "placement failed":
        return f"unable to place ({comb})"
    return f"incomplete ({comb})"


# design rows: (label, dir with stat jsons, legacy ecp5 log, legacy xil log, model, variant)
ROWS = [
    ("JEDI p8x3f P=8 spatial, no DA", JEDI / "graphite_folded_p8",
     JEDI / "graphite_folded_p8/synth.log", JEDI / "graphite_folded_p8/synth_xilinx.log",
     "JEDI p8x3f (67% acc)", "spatial P=8, no DA"),
    ("JEDI p8x3f P=4 folded, no DA", JEDI / "graphite_folded_p4",
     JEDI / "graphite_folded_p4/synth.log", JEDI / "graphite_folded_p4/synth_xilinx.log",
     "JEDI p8x3f (67% acc)", "folded P=4, no DA"),
    ("JEDI p8x3f P=2 folded, no DA", JEDI / "graphite_folded_p2",
     JEDI / "graphite_folded_p2/synth.log", JEDI / "graphite_folded_p2/synth_xilinx.log",
     "JEDI p8x3f (67% acc)", "folded P=2, no DA"),
    ("JEDI p8x3f P=1 max fold, no DA", JEDI / "graphite_folded_p1",
     JEDI / "graphite_folded_p1/synth.log", JEDI / "graphite_folded_p1/synth_xilinx.log",
     "JEDI p8x3f (67% acc)", "max fold P=1, no DA"),
    ("JEDI p8x3f P=8 DA", data("jedi8_da_p8"), None, None,
     "JEDI p8x3f (67% acc)", "spatial P=8, DA"),
    ("JEDI p8x3f P=3 DA", data("jedi8_da_p3"), None, None,
     "JEDI p8x3f (67% acc)", "folded P=3, DA"),
    ("JEDI p16x16f P=16 spatial, no DA", data("jedi16_noda_p16"), None, None,
     "JEDI p16x16f (79% acc)", "spatial P=16, no DA"),
    ("JEDI p16x16f P=2 folded, no DA", data("jedi16_noda_p2"), None, None,
     "JEDI p16x16f (79% acc)", "folded P=2, no DA"),
    ("JEDI p16x16f P=16 DA", data("jedi16_da_p16"), None, None,
     "JEDI p16x16f (79% acc)", "spatial P=16, DA"),
    ("JEDI p16x16f P=3 DA", data("jedi16_da_p3"), None, None,
     "JEDI p16x16f (79% acc)", "folded P=3, DA"),
    ("transformer f1 spatial, no DA", data("tra_da_f1"), None, None,
     "transformer (seeded)", "spatial f=1, no DA ‡"),
    ("transformer f4 folded, no DA", data("tra_da_f4"), None, None,
     "transformer (seeded)", "folded f=4, no DA ‡"),
    ("transformer f1 spatial, DA", data("tra_da_f1"), None, None,
     "transformer (seeded)", "spatial f=1, DA→fell back *"),
    ("transformer f4 folded, DA", data("tra_da_f4"), None, None,
     "transformer (seeded)", "folded f=4, DA→fell back *"),
    ("linformer f1 spatial, no DA", data("lin_da_f1"), None, None,
     "Linformer (seeded)", "spatial f=1, no DA ‡"),
    ("linformer f4 folded, no DA", data("lin_da_f4"), None, None,
     "Linformer (seeded)", "folded f=4, no DA ‡"),
    ("linformer f1 spatial, DA", data("lin_da_f1"), None, None,
     "Linformer (seeded)", "spatial f=1, DA→fell back *"),
    ("linformer f4 folded, DA", data("lin_da_f4"), None, None,
     "Linformer (seeded)", "folded f=4, DA→fell back *"),
]

# measured 2026-07-28; the DA P=1 emit was not stored to out/ (numbers from the
# session record in the research wiki, questions/da-optimize-folded-kernels)
PRIOR = {
    "JEDI DA p1 max fold": dict(
        model="JEDI p8x3f (67% acc)", variant="max fold P=1, DA (cited)",
        ecp5=dict(lut4=35_094, ccu=40_913, mult=0, ff=1_218),
        xil=dict(lut=65_493, carry=22_496, dsp=0, ff=1_340, inv=None, muxf8=0),
        pnr="unable to place (144,186/83,640 = 172% comb)",
        packed=144_186),
}

# the three devices the OPEN flow can actually target end-to-end
DEVICES = [
    dict(name="Lattice ECP5-85", fabric="ecp5", lut=83_640, carry=None, dsp=156,
         lutname="LUT4-eq", dspname="MULT18X18D"),
    dict(name="Artix-7 XC7A200T", fabric="xil", lut=134_600, carry=33_650, dsp=740,
         lutname="LUT6", dspname="DSP48E1"),
    dict(name="Kintex-7 XC7K325T", fabric="xil", lut=203_800, carry=50_950, dsp=840,
         lutname="LUT6", dspname="DSP48E1"),
]


def pct(n, cap):
    return f"{100.0 * n / cap:.0f}%"


def device_verdict(dev, e, x, packed=None):
    """(lut_used, verdict, binding) for one design on one device.

    ECP5: prefer the PACKED TRELLIS_COMB from a real nextpnr run; fall back to
    comb-equiv (LUT4 + 2*CCU2C), which is nextpnr's pre-packing figure and
    UNDER-predicts packed occupancy by ~+4 COMB per carry chain — so a fallback
    verdict that fits only marginally is flagged rather than asserted.
    Xilinx: needs LUTs AND CARRY4 sites (one per slice) AND DSPs; the LUT budget
    is additionally stress-tested against LUT+INV for DA designs.
    """
    if dev["fabric"] == "ecp5":
        if not e:
            return None, "pending", ""
        comb_eq = e["lut4"] + 2 * e["ccu"]
        lut = packed if packed is not None else comb_eq
        over = []
        if lut > dev["lut"]:
            over.append("logic")
        if e["mult"] > dev["dsp"]:
            over.append("DSP")
        if over:
            return lut, "no", "+".join(over)
        if packed is not None:
            return lut, "FITS", ""
        # No place attempt: comb-equiv is the PRE-pack figure and packing inflated
        # it by +10.4%..+23.3% on the two designs where both are known. Refuse to
        # claim a fit inside that band -- a "FITS?" still reads as a fit.
        if comb_eq * 1.233 <= dev["lut"]:
            return lut, "FITS (est.)", ""
        return lut, "needs P&R", "pre-pack est. within packing overhead of cap"
    if not x:
        return None, "pending", ""
    need = slices_needed(x)
    over, soft = [], []
    if dev["carry"] and need > dev["carry"]:
        over.append("slices")
    elif dev["carry"] and x.get("inv") is None:
        soft.append("INV not recorded")
    elif dev["carry"] and x.get("inv"):
        worst = dict(x, lut=x["lut"] + x["inv"])
        if slices_needed(worst) > dev["carry"]:
            soft.append("slices if INV cost LUTs")
    if x["dsp"] > dev["dsp"]:
        over.append("DSP")
    if over:
        return need, "no", "+".join(over + soft)
    if not soft:
        return need, "FITS", ""
    if soft == ["INV not recorded"]:
        return need, "FITS (unverified)", ""
    return need, "FITS*", "+".join(soft)


def main():
    lines = ["# FPGA fit sweep — spatial vs folded, all networks", ""]
    lines += ["Generated by `bench/fpga_fit.py` from the per-design artifacts",
              "(`stat_*.json`, `synth*.log`, `pnr_ecp5.log`) stored next to each design.",
              "See the module docstring for method + caveats (yosys open flow, not Vivado;",
              "UltraScale+ approximate; ECP5 verdicts are real nextpnr place attempts).", ""]

    lines += ["## ECP5-85 (83,640 COMB cells = 41,820 slices; 156 MULT18X18D; "
              "365 I/O)", "",
              "`comb-eq` is the PRE-pack proxy; nextpnr's packed figure is in the",
              "verdict and runs 10-23% higher. I/O counts the emitted top's fully",
              "parallel interface — a harness property, not a deployment one.", "",
              "| design | LUT4 | CCU2C | comb-eq | %comb (pre-pack) | MULT | FF | "
              "I/O | nextpnr --85k verdict |",
              "|---|---|---|---|---|---|---|---|---|"]
    collected, _dirs = [], {}
    for label, ddir, elog, xlog, model, variant in ROWS:
        _dirs[label] = ddir
        e = ecp5_from(ddir, elog)
        x = xil_from(ddir, xlog)
        v = pnr_verdict(ddir)
        collected.append((label, e, x, v, model, variant, packed_comb(ddir),
                          run_state(ddir, "ecp5"), run_state(ddir, "xilinx")))
    for label, prior in PRIOR.items():
        collected.append((label + " *", prior["ecp5"], prior["xil"], prior["pnr"],
                          prior["model"], prior["variant"] + " *",
                          prior.get("packed"), "cited", "cited"))

    for label, e, x, v, _m, _va, _pk, _se, _sx in collected:
        if not e:
            lines.append(f"| {label} | pending | | | | | | |")
            continue
        comb = e["lut4"] + 2 * e["ccu"]
        io = packed_io(_dirs.get(label))
        iocell = f"{io[0]:,}/{io[1]} = {100*io[0]//io[1]}%" if io else "—"
        lines.append(f"| {label} | {e['lut4']:,} | {e['ccu']:,} | {comb:,} | "
                     f"{pct(comb, ECP5['comb'])} | {e['mult']:,} | {e['ff']:,} | "
                     f"{iocell} | {v or '—'} |")

    lines += ["", "## Xilinx (yosys synth_xilinx; SYNTHESIS-LEVEL, never placed)", "",
              "Slices = max(ceil(LUT/4), CARRY4 + MUXF8) — the real budget; %A200T is",
              "of its 33,650 slices, not of its LUTs.", "",
              "| design | LUT | CARRY4 | MUXF8 | slices | %A200T slices | DSP48E1 | "
              "fits A200T? | first fitting part |",
              "|---|---|---|---|---|---|---|---|---|"]
    for label, e, x, v, _m, _va, _pk, _se, _sx in collected:
        if not x:
            lines.append(f"| {label} | not measured | | | | | | | |")
            continue
        need = slices_needed(x)
        _, verd, why = device_verdict(DEVICES[1], e, x)
        lines.append(f"| {label} | {x['lut']:,} | {x['carry']:,} | "
                     f"{x.get('muxf8', 0):,} | {need:,} | "
                     f"{pct(need, A200T[2])} | {x['dsp']:,} | "
                     f"{verd}{(' — ' + why) if why else ''} | {smallest_fit(x)} |")

    # ---- the headline view: 3 devices x 3 models x variants ---------------
    lines += ["", "## Three devices × three models — LUTs and fit", "",
              "Each fabric is measured in its OWN units — nothing in one column is",
              "comparable with another. ECP5 = COMB cells (of 83,640); Xilinx = SLICES",
              "(of 33,650 / 50,950), since LUTs and carry share one slice budget.",
              "`no (X)` names the resource that overflows.", "",
              "ECP5 cells read `(packed)` when a real nextpnr place attempt produced",
              "them — authoritative — and `(est.)` for the synthesis proxy",
              "comb-equiv = LUT4 + 2×CCU2C. The proxy is nextpnr's PRE-packing figure",
              "and under-predicts packed occupancy by +10.4%..+23.3% (the two designs",
              "where both are known), so a fit is claimed from it only with 23% margin;",
              "inside that band the verdict is `needs P&R`, not a hedged yes.", "",
              "Xilinx slices exclude INV, which DA designs emit heavily (CSD recoding);",
              "the INV count is shown and `FITS*` marks a row that fits only if the",
              "placer absorbs them into downstream LUT INITs for free.", "",
              "| model | variant | ECP5 COMB | ECP5-85 | MULT | Xilinx slices | DSP | "
              "A200T | K325T |",
              "|---|---|---|---|---|---|---|---|---|"]
    order = {"JEDI p8x3f (67% acc)": 0, "JEDI p16x16f (79% acc)": 1,
             "transformer (seeded)": 2, "Linformer (seeded)": 3}
    for label, e, x, v, model, variant, pk, se, sx in sorted(
            collected, key=lambda r: order.get(r[4], 9)):
        eL, eV, eB = device_verdict(DEVICES[0], e, x, pk)
        aL, aV, aB = device_verdict(DEVICES[1], e, x)
        kL, kV, kB = device_verdict(DEVICES[2], e, x)
        ecell = (f"{eL:,}" + (" (packed)" if pk is not None else " (est.)")
                 if eL is not None else "—")
        xcell = "—"
        if aL is not None:
            xcell = f"{aL:,}"
            if x.get("inv"):
                xcell += f" (+{x['inv']:,} INV)"
        dcell = f"{x['dsp']:,}" if x else "—"
        mcell = f"{e['mult']:,}" if e else "—"
        def fmt(vd, b, state="measured"):
            if vd == "pending":
                return {"FAILED": "**FAILED**", "missing": "not run"}.get(
                    state, "not run")
            return vd if vd != "no" else f"no ({b})"
        lines.append(f"| {model} | {variant} | {ecell} | {fmt(eV, eB, se)} | "
                     f"{mcell} | {xcell} | {dcell} | {fmt(aV, aB, sx)} | "
                     f"{fmt(kV, kB, sx)} |")

    lines += ["", "Device capacities: ECP5-85 (LFE5U-85F) 83,640 COMB cells "
              "(= 41,820 slices) / 156 MULT18X18D · XC7A200T 134,600 LUT6 / "
              "33,650 slices / 740 DSP48E1 · XC7K325T 203,800 LUT6 / 50,950 "
              "slices / 840 DSP48E1.", "",
              "Only ECP5-85 is targeted end-to-end (real nextpnr place attempts).",
              "The Xilinx columns are yosys synth_xilinx SYNTHESIS-LEVEL: nothing",
              "here has been placed or routed on Xilinx (no nextpnr-xilinx binary,",
              "no Xilinx chipdb; openXC7's prjxray-db covers XC7A200T only and its",
              "chipdb build OOM'd).", "",
              "Xilinx fit is scored on SLICES = max(ceil(LUT/4), CARRY4 + MUXF8),",
              "an optimistic FLOOR — LUT and carry are one budget, not two.", "",
              "`*` = cited from a session record, NOT a stored artifact; its INV and",
              "I/O were never recorded, so its verdict cannot be INV-stress-tested",
              "(shown as `FITS (unverified)`). Being re-emitted to replace it.", "",
              "Transformer/Linformer weights are SEEDED, not trained — their areas",
              "are not representative and are not comparable to the JEDI rows.", "",
              "`DA→fell back` rows are NOT DA-optimized. Verified 2026-08-05: with",
              "the OQ-da-002 guard (commit c72e8b0), ALL 10 of 10 kernels in both",
              "transformer-family models contain wrap-prone Quantize scalars, so",
              "every kernel falls back to the multiplier emit — `optimize=True`",
              "produces byte-identical Verilog to `optimize=False` (10,739 lines,",
              "2,830 shift_adder + 2,732 multiplier either way; probe_da.py).",
              "Consequence: the `fold_transformer_da`/`fold_linformer_da` gates",
              "compare a design with ITSELF, so their `da_equivalent_vs_multiplier:",
              "true` is VACUOUS and cannot distinguish 'DA is bit-exact' from 'DA",
              "never ran'. Root cause is the SEEDED weights: untrained HGQ",
              "quantizers overflow constantly, and wrap semantics are exactly what",
              "the guard protects. The JEDI path (optimisation/network.py) is",
              "unaffected — its DA rows measure 0 DSP vs 6,999, so DA is real there.", "",
              "`‡` the no-DA and DA rows of a transformer-family pair share ONE",
              "measurement: their duts are byte-identical (md5-verified), so a",
              "second synthesis would measure the same netlist twice.", ""]
    OUT.write_text("\n".join(lines))
    print(f"wrote {OUT}")

    # Machine-readable export so downstream artifacts (the overview deck) render
    # MEASURED values instead of hand-copied ones that silently go stale.
    export = []
    for label, e, x, v, model, variant, pk, se, sx in collected:
        row = dict(label=label, model=model, variant=variant,
                   ecp5_state=se, xil_state=sx)
        if e:
            row["ecp5"] = dict(lut4=e["lut4"], ccu=e["ccu"],
                               comb_eq=e["lut4"] + 2 * e["ccu"],
                               mult=e["mult"], ff=e["ff"], packed=pk,
                               pnr=v)
        if x:
            need = slices_needed(x)
            row["xil"] = dict(lut=x["lut"], carry=x["carry"],
                              muxf8=x.get("muxf8", 0), slices=need,
                              dsp=x["dsp"], inv=x.get("inv"),
                              pct_a200t=round(100 * need / A200T[2], 1),
                              pct_k325t=round(100 * need / XC7[2][2], 1),
                              smallest=smallest_fit(x))
        for dev_i, key in ((0, "ecp5_fit"), (1, "a200t_fit"), (2, "k325t_fit")):
            _, verd, why = device_verdict(DEVICES[dev_i], e, x,
                                          pk if dev_i == 0 else None)
            row[key] = verd if not why else f"{verd} ({why})"
        export.append(row)
    js = DATA / "summary.json"
    js.parent.mkdir(parents=True, exist_ok=True)
    js.write_text(json.dumps(dict(
        devices=[dict(name=d["name"], lut=d["lut"], carry=d.get("carry"),
                      dsp=d["dsp"]) for d in DEVICES],
        rows=export), indent=1))
    print(f"wrote {js}")


if __name__ == "__main__":
    main()
