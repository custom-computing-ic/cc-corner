"""Reproduce JEDI-linear paper Table I numbers using the OFFICIAL trained
checkpoints from calad0i/JEDI-linear (official_models.tar.gz).

Two unblocks landed today:
1. ``hgq2 0.1.9`` ships the ``alkaid_keras`` second-level plugin entry
   point, so HGQ models can be ingested by ``alkaid convert``.
2. The JEDI-linear paper's reproduction repo ships all 20 trained
   ``.keras`` checkpoints (in ``official_models.tar.gz``, 38 MB).

Together: we can now reproduce the paper's LUT/latency numbers from
the trained models directly. This script does that for a few variants,
saving results next to the existing ``bench/alkaid_paper/`` outputs.

Default model source:
    The perm-invariant checkpoints have been committed in this directory
    under ``models/`` (10 .keras files, 8.5 MB total). The script picks
    those up automatically. Override with ``JEDI_MODELS_ROOT=<dir>`` to
    point at a fresh extraction of ``official_models.tar.gz`` from
    https://github.com/calad0i/JEDI-linear if needed.

Numbers we expect from the JEDI-linear paper Table I (perm-invariant
variants on hls4ml jet dataset, VU13P):
    | Particles | Features | Accuracy | Latency | LUT |
    |---|---|---|---|---|
    |  8 |  3 | 66.5% |  79 ns | 136k |
    |  8 | 16 | 73.8% |  67 ns |  72k |
    | 16 | 16 | ?     | ?      | ?    |
    | 32 | 16 | 81.4% |  79 ns | 147k |

Env: runs in ``~/.venvs/alkaid`` (shells out to that venv's ``alkaid`` CLI).
Invoke with no args; env vars ``JEDI_MODELS_ROOT`` (override the models dir),
``JEDI_RUN_BIG`` (add the 128-particle model), ``JEDI_RUN_ALL`` (run every
checkpoint) tune the run.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path

_HERE = Path(__file__).resolve().parent
# Prefer the committed local models/ dir; fall back to the unpacked tarball
# at /tmp/JEDI-linear/extracted/official_models for full-tree access.
MODELS_ROOT = Path(
    os.environ.get(
        "JEDI_MODELS_ROOT",
        str(_HERE / "models") if (_HERE / "models").exists()
        else "/tmp/JEDI-linear/extracted/official_models",
    )
)

OUT_ROOT = Path(__file__).resolve().parent / "out"
OUT_ROOT.mkdir(parents=True, exist_ok=True)


def find_keras_checkpoints(root: Path) -> list[tuple[str, Path]]:
    """Return ``[(variant_name, .keras path), ...]`` for every model under root.

    Handles two layouts:
    - Flat ``models/`` dir with files named ``{feat}feat[-perminv]_p{N}_*.keras``
      (the local committed layout in this directory).
    - The original tarball layout: ``{N}-feature[-perminv]/jet_classifier_large_{P}/models/*.keras``.

    variant_name shape: ``{feat}feat[-perminv]_p{N}_acc{xx.xx}``
    """
    if not root.exists():
        raise FileNotFoundError(
            f"models root not found: {root}\n"
            f"Either commit the .keras files into models/ next to this script "
            f"or extract official_models.tar.gz and point JEDI_MODELS_ROOT at it."
        )
    results = []
    candidates = sorted(root.rglob("*.keras"))
    for kf in candidates:
        # Layout 1: flat name-encoded {feat}feat-perminv_p{N}_*.keras
        m = re.match(r'(\d+)feat(-perminv)?_p(\d+)_', kf.name)
        if m:
            n_feat, perminv, n_part = m.group(1), m.group(2) or "", m.group(3)
        else:
            # Layout 2: original tarball path
            m = re.search(r'/(\d+)-feature(-perminv)?/.*_large_(\d+)/', str(kf))
            if not m:
                continue
            n_feat, perminv, n_part = m.group(1), m.group(2) or "", m.group(3)
        acc_m = re.search(r'acc=([\d.]+)%', kf.name)
        acc = acc_m.group(1) if acc_m else "??.??"
        variant = f"{n_feat}feat{perminv}_p{n_part}_acc{acc}"
        results.append((variant, kf))
    return results


def run_one(variant: str, model_path: Path) -> dict:
    """Convert a single .keras file via Alkaid CLI; capture metadata."""
    # Shell out to the alkaid CLI so the surrounding env is exactly what
    # ``alkaid convert`` would see in normal use.
    import subprocess

    out_dir = OUT_ROOT / variant
    out_dir.mkdir(parents=True, exist_ok=True)

    # Find the alkaid CLI script in the same venv as the Python interpreter
    alkaid_bin = str(Path(sys.executable).parent / "alkaid")
    t0 = time.perf_counter()
    cmd = [
        alkaid_bin, "convert",
        str(model_path), str(out_dir),
        "--flavor", "verilog",
        "--latency-cutoff", "5",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=1200)
    t = time.perf_counter() - t0

    if res.returncode != 0:
        print(f"  [FAIL] {variant}\n  stderr: {res.stderr[-500:]}")
        return {"variant": variant, "model_path": str(model_path), "ok": False,
                "error": res.stderr[-500:], "compile_seconds": round(t, 1)}

    # Parse metadata.json that Alkaid writes
    meta = json.loads((out_dir / "metadata.json").read_text())
    mismatches_p = out_dir / "mismatches.json"
    mismatches = None
    if mismatches_p.exists():
        m = json.loads(mismatches_p.read_text())
        # File reports something like {"total": 655360, "mismatches": 0}
        mismatches = m

    result = {
        "variant": variant,
        "model_path": str(model_path),
        "ok": True,
        "predicted_LUTs": meta["cost"],
        "latency_cycles": meta["latency"],
        "reg_bits": meta["reg_bits"],
        "clock_period_ns": meta["clock_period"],
        "part_name": meta["part_name"],
        "bit_exact_check": mismatches,
        "compile_seconds": round(t, 1),
    }
    print(f"  {variant:<32}  LUTs={result['predicted_LUTs']:>10,.0f}  "
          f"lat={result['latency_cycles']}c  "
          f"regs={result['reg_bits']:>5}  "
          f"compile={result['compile_seconds']}s  "
          f"bit-exact={'OK' if (mismatches and mismatches.get('mismatches', 0) == 0) else '?'}")
    return result


def main() -> None:
    """Discover the trained checkpoints, convert a selected subset via Alkaid,
    and write out/results.json + out/results.md (with the paper Table I compare).
    Selection follows `wanted_order`, extended by JEDI_RUN_BIG / JEDI_RUN_ALL."""
    print("=" * 76)
    print("  JEDI-linear official-checkpoint reproduction via Alkaid")
    print(f"  models root: {MODELS_ROOT}")
    print("=" * 76)
    all_models = find_keras_checkpoints(MODELS_ROOT)
    print(f"  found {len(all_models)} trained checkpoints in tree")
    print()

    # Order matters — small variants first so partial progress is useful even
    # if we don't run all the way to 128. The 128-particle 16-feature model
    # alone took 2h on macOS arm64; rerun separately with JEDI_RUN_BIG=1 if
    # needed.
    wanted_order = [
        "16feat-perminv_p8_",
        "3feat-perminv_p8_",
        "16feat-perminv_p16_",
        "3feat-perminv_p16_",
        "16feat-perminv_p32_",
        "16feat-perminv_p64_",
    ]
    if os.environ.get("JEDI_RUN_BIG"):
        wanted_order.append("16feat-perminv_p128_")
    selected = []
    for prefix in wanted_order:
        selected.extend([(v, p) for v, p in all_models if v.startswith(prefix)])
    print(f"  running {len(selected)} variants (set JEDI_RUN_ALL=1 for all)\n")

    if os.environ.get("JEDI_RUN_ALL"):
        selected = all_models
        print(f"  JEDI_RUN_ALL set — running ALL {len(selected)} variants\n")

    results = []
    for variant, path in selected:
        results.append(run_one(variant, path))

    # Write summaries
    (OUT_ROOT / "results.json").write_text(json.dumps(results, indent=2))

    md = [
        "# JEDI-linear official-checkpoint reproduction",
        "",
        ("Run via `alkaid convert` on the trained `.keras` checkpoints "
         "from [calad0i/JEDI-linear](https://github.com/calad0i/JEDI-linear)'s "
         "`official_models.tar.gz`. Unblocked by `hgq2 0.1.9` (which "
         "ships the missing `alkaid_keras` plugin)."),
        "",
        ("All numbers are Alkaid's analytical perf-model predictions on "
         "macOS arm64 — **not** Vivado post-route. For true LUT/latency, "
         "rerun `build_vivado_prj.tcl` in each output dir on a Vivado-capable "
         "Linux box."),
        "",
        "| Variant | Predicted LUTs | Latency (c) | Reg bits | Bit-exact | Compile (s) |",
        "|---|---:|---:|---:|---|---:|",
    ]
    for r in results:
        if not r.get("ok"):
            md.append(f"| `{r['variant']}` | FAILED | — | — | — | {r['compile_seconds']} |")
            continue
        bx = r.get("bit_exact_check")
        bx_str = (f"{bx['total']-bx['mismatches']}/{bx['total']}"
                  if bx and 'total' in bx else "—")
        md.append(
            f"| `{r['variant']}` | "
            f"{r['predicted_LUTs']:,.0f} | "
            f"{r['latency_cycles']} | "
            f"{r['reg_bits']:,} | "
            f"{bx_str} | "
            f"{r['compile_seconds']} |"
        )
    md.append("")
    md.append("**Paper Table I (JEDI-linear FPT '25) — perm-invariant variants on VU13P, post-route:**")
    md.append("")
    md.append("| Particles | Features | Accuracy | Latency | LUT |")
    md.append("|---|---|---|---|---|")
    md.append("|  8 |  3 | 66.5% |  79 ns | 136k |")
    md.append("|  8 | 16 | 73.8% |  67 ns |  72k |")
    md.append("| 32 | 16 | 81.4% |  79 ns | 147k |")
    md.append("| 64 | 16 | 82.4% |  93 ns | 192k |")
    md.append("")
    md.append("Compare to the predicted-LUT column above to gauge how well Alkaid's "
              "analytical perf model tracks Vivado post-route on these specific "
              "designs.")
    md_path = OUT_ROOT / "results.md"
    md_path.write_text("\n".join(md) + "\n")
    print(f"\nwrote {md_path}")


if __name__ == "__main__":
    main()
