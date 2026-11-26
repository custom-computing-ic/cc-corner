"""
Parse Vivado post-route reports into a comparison JSON — no Xilinx/alkaid/
heterograph deps, pure stdlib, so it runs anywhere (on the cluster right
after the flow, or locally after copying the reports back).

    python parse_vivado_reports.py <output_dir> [<output_dir> ...] \
        [--period 5.0] [--json out.json]

Each <output_dir> is the `output_<project>` directory the build TCL writes
(it contains reports/<project>_post_route_util.rpt and _post_route_timing.rpt).
Pass the Graphite and Alkaid output dirs together to get the real post-route
LUT / FF / Fmax ratio side by side — the numbers that replace the surrogate
170,578-vs-129,752 estimate.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path


def _find(report_dir: Path, suffix: str) -> Path | None:
    """First file in `report_dir` matching ``*_{suffix}``, or None."""
    hits = list(report_dir.glob(f"*_{suffix}"))
    return hits[0] if hits else None


def _int(s: str) -> int | None:
    """Parse a (comma-grouped) integer string, or None if it isn't one."""
    s = s.strip().replace(",", "")
    return int(s) if re.fullmatch(r"\d+", s) else None


def parse_utilization(rpt: Path) -> dict:
    """Pull the headline resource rows from a report_utilization text table.
    Rows look like:  | CLB LUTs | 12345 | ... """
    want = {
        "clb_luts": r"CLB LUTs\*?",
        "lut_logic": r"LUT as Logic",
        "lut_memory": r"LUT as Memory",
        "clb_registers": r"CLB Registers",
        "carry8": r"CARRY8",
        "dsps": r"DSPs?",
        "f7_muxes": r"F7 Muxes",
        "f8_muxes": r"F8 Muxes",
    }
    out: dict[str, int] = {}
    text = rpt.read_text(errors="replace")
    for line in text.splitlines():
        if "|" not in line:
            continue
        cells = [c.strip() for c in line.split("|")]
        if len(cells) < 3:
            continue
        name = cells[1]
        for key, pat in want.items():
            if key in out:
                continue
            if re.fullmatch(pat, name):
                v = _int(cells[2])
                if v is not None:
                    out[key] = v
    return out


def parse_timing(rpt: Path, period: float) -> dict:
    """Pull WNS/TNS from a report_timing_summary and derive achieved
    period + Fmax. For an out-of-context combinational design with no clock
    the summary has no setup section — we flag that."""
    text = rpt.read_text(errors="replace")
    out: dict[str, float | bool | None] = {"target_period_ns": period}

    # The setup slack lives in the "Design Timing Summary" table: the first
    # numeric row under headers WNS(ns) TNS(ns) ...
    m = re.search(r"Design Timing Summary.*?\n((?:.*\n)*?)\s*"
                  r"(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(\d+)\s+(\d+)",
                  text)
    if m:
        wns = float(m.group(2))
        tns = float(m.group(3))
        out["wns_ns"] = wns
        out["tns_ns"] = tns
        out["met_timing"] = wns >= 0.0
        achieved = period - wns          # slack = period - data path
        out["achieved_period_ns"] = round(achieved, 4)
        out["fmax_mhz"] = round(1000.0 / achieved, 2) if achieved > 0 else None
    else:
        out["note"] = ("no setup timing found — likely a combinational, "
                       "unconstrained design (no clock/XDC): route gives "
                       "LUTs but not Fmax")
    return out


def parse_project(output_dir: Path, period: float) -> dict:
    """Parse one build's post-route utilization + timing reports.

    Args:
        output_dir: the ``output_<project>`` dir (or its ``reports/`` subdir).
        period: target clock period (ns) for the achieved-Fmax derivation.

    Returns:
        record dict with 'utilization', 'timing', and any warnings.
    """
    rdir = output_dir / "reports"
    if not rdir.is_dir():
        # allow passing the reports dir directly
        rdir = output_dir if output_dir.name == "reports" else output_dir
    util_rpt = _find(rdir, "post_route_util.rpt")
    time_rpt = _find(rdir, "post_route_timing.rpt")
    rec: dict = {"project_dir": str(output_dir)}
    if util_rpt:
        rec["utilization"] = parse_utilization(util_rpt)
        rec["_util_report"] = str(util_rpt)
    else:
        rec["utilization"] = {}
        rec["warning"] = f"no *_post_route_util.rpt under {rdir}"
    if time_rpt:
        rec["timing"] = parse_timing(time_rpt, period)
    else:
        rec.setdefault("timing", {})["note"] = \
            f"no *_post_route_timing.rpt under {rdir}"
    return rec


def main(argv: list[str] | None = None) -> int:
    """Parse each output dir, print the side-by-side table (LUT/FF/DSP/Fmax),
    and optionally write the comparison JSON (`--json`). Returns 0."""
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("output_dirs", nargs="+",
                    help="output_<project> dir(s) written by build_vivado_prj.tcl")
    ap.add_argument("--period", type=float, default=5.0,
                    help="target clock period in ns (XDC uses 5.0 = 200 MHz)")
    ap.add_argument("--json", default=None, help="write the comparison to this file")
    args = ap.parse_args(argv)

    records = [parse_project(Path(d), args.period) for d in args.output_dirs]

    # human-readable table
    hdr = f"{'project':<40} {'CLB LUTs':>10} {'FF':>10} {'DSP':>6} {'Fmax MHz':>10} {'WNS ns':>8}"
    print(hdr)
    print("-" * len(hdr))
    for r in records:
        u = r.get("utilization", {})
        t = r.get("timing", {})
        name = Path(r["project_dir"]).name
        print(f"{name:<40} {u.get('clb_luts', '-'):>10} "
              f"{u.get('clb_registers', '-'):>10} {u.get('dsps', '-'):>6} "
              f"{str(t.get('fmax_mhz', '-')):>10} {str(t.get('wns_ns', '-')):>8}")

    if len(records) == 2:
        a, b = records
        la = a["utilization"].get("clb_luts")
        lb = b["utilization"].get("clb_luts")
        if la and lb:
            print(f"\nLUT ratio {Path(a['project_dir']).name} / "
                  f"{Path(b['project_dir']).name} = {la / lb:.3f}")

    if args.json:
        Path(args.json).write_text(json.dumps(
            {"period_ns": args.period, "projects": records}, indent=2))
        print(f"\nwritten {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
