"""yosys synth_ecp5 of the pipeline's real (alkaid) emit, per model.

    PYTHONPATH=. python bench/run_synthesis.py [model ...]

For each model: run CompilerPipeline (emit-alkaid, factor 1, multiplier
path), collect the assembled top .v + per-segment kernel sources (statics
deduplicated), synthesize with yosys synth_ecp5, and report LUT4 / CCU2C /
comb-equiv (LUT4 + 2*CCU2C, the pre-packing metric per fpga_fit.py's method
notes) / DSP / FF against the ECP5-85 caps (83,640 comb-equiv, 156 DSP).
Writes stat_ecp5.json + synth log under bench/<b>/out/pipeline_synth/<m>/.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from compiler_pipeline import CompilerPipeline  # noqa: E402

YOSYS = Path.home() / "oss-cad-suite" / "bin" / "yosys"
MODELS = {
    "cnn_digits":   "bench/cnn_digits/graph",
    "cnn_ops":      "bench/cnn_ops/graph",
    "lut_digits":   "bench/lut_digits/graph",
    "jedi_p8x3f":   "bench/jedi_linear_official/graph_p8x3f",
    "jedi_p16x16f": "bench/jedi_linear_official/graph_p16x16f",
}
CAP_COMB, CAP_DSP = 83_640, 156


def sources(emit_dir: Path, top_v: Path) -> list[Path]:
    srcs = [top_v]
    static_seen = set()
    for seg in sorted(p for p in emit_dir.iterdir() if (p / "rtl" / "src").is_dir()):
        src = seg / "rtl" / "src"
        srcs += sorted(src.glob("*.v"))
        for st in sorted((src / "static").glob("*.v")):
            if st.name not in static_seen:      # identical statics per segment
                static_seen.add(st.name)
                srcs.append(st)
    return srcs


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    wanted = sys.argv[1:] or list(MODELS)
    failures = []
    for name in wanted:
        rel = MODELS[name]
        bench_dir = root / rel
        out = bench_dir.parent / "out" / "pipeline_synth" / name
        out.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        try:
            result = CompilerPipeline(fold_factor=1)(bench_dir)
            meta = result.task_results["emit-alkaid"].metadata
            emit_dir = Path(meta["out_dir"])
            top_v = Path(meta["meta"]["verilog_path"])
            srcs = sources(emit_dir, top_v)
            script = out / "synth.ys"
            script.write_text(
                "\n".join(f"read_verilog {s}" for s in srcs) + "\n"
                + "hierarchy -top folded_opnet\n"
                + "setattr -unset rom_style\n"       # async ROMs -> plain LUT logic
                + "synth_ecp5 -top folded_opnet\n"
                + f"tee -o {out / 'stat_ecp5.json'} stat -json\n")
            t_emit = time.time() - t0
            proc = subprocess.run([str(YOSYS), "-q", "-s", str(script)],
                                  capture_output=True, text=True, timeout=14400)
            (out / "synth.log").write_text(proc.stdout + "\n--STDERR--\n" + proc.stderr)
            if proc.returncode != 0:
                raise RuntimeError(f"yosys exit {proc.returncode}: "
                                   f"{proc.stderr.strip().splitlines()[-1][:160] if proc.stderr.strip() else 'see synth.log'}")
            stat = json.loads((out / "stat_ecp5.json").read_text())
            design = stat["design"] if "design" in stat else list(stat["modules"].values())[0]
            cells = design.get("num_cells_by_type", {})
            lut4 = cells.get("LUT4", 0); ccu2 = cells.get("CCU2C", 0)
            dsp = cells.get("MULT18X18D", 0)
            ff = sum(v for k, v in cells.items() if k.startswith("TRELLIS_FF"))
            comb = lut4 + 2 * ccu2
            dt = time.time() - t0
            print(f"  {name:14s} PASS  emit {t_emit:6.1f}s synth {dt - t_emit:7.1f}s  "
                  f"LUT4 {lut4:7d}  CCU2C {ccu2:6d}  comb-equiv {comb:7d} "
                  f"({100*comb/CAP_COMB:5.1f}% of 85F)  DSP {dsp:4d} "
                  f"({100*dsp/CAP_DSP:5.1f}%)  FF {ff}", flush=True)
        except Exception as exc:  # noqa: BLE001 — sweep must finish
            dt = time.time() - t0
            failures.append(name)
            (out / "error.txt").write_text(f"{type(exc).__name__}: {exc}")
            print(f"  {name:14s} FAIL  {dt:7.1f}s  {type(exc).__name__}: {str(exc)[:180]}",
                  flush=True)
    print(f"\n== {len(wanted) - len(failures)} synthesized, {len(failures)} failed "
          f"({', '.join(failures) or 'none'}) ==")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
