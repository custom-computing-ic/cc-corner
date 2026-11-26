"""One-command verification driver.

Runs the check battery — each check dispatched to ITS interpreter (alkaid venv or
heterograph) as a subprocess, so a single command spans both stacks. Every check
returns the shared exit code (0 pass / 1 fail / 2 skip); the driver aggregates to
a summary + one exit code (nonzero for failures or unexpected exits; skips do not fail).

    <heterograph-python> -m evaluation                 # everything
    <heterograph-python> -m evaluation --group fold
    <heterograph-python> -m evaluation --tier preservation
    <heterograph-python> -m evaluation fold_synthetic rtl
    <heterograph-python> -m evaluation --list

Interpreters (override via env): heterograph = the python running this driver
(HETEROGRAPH_PYTHON), alkaid = ALKAID_PYTHON (~/.venvs/alkaid/bin/python).
Full per-check output is saved under results/<name>.log.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from preservation.harness import REPO, DEFAULT_ALKAID_PYTHON
from evaluation.targets import CHECKS, CHECKS_BY_NAME

HETERO_PY = os.environ.get("HETEROGRAPH_PYTHON", sys.executable)
ALKAID_PY = str(DEFAULT_ALKAID_PYTHON)
RESULTS = Path(__file__).resolve().parent / "results"
_VERDICT = {0: "PASS", 1: "FAIL", 2: "SKIP"}


def _interp(check) -> str:
    return ALKAID_PY if check.interp == "alkaid" else HETERO_PY


def _select(args) -> list:
    if args.names:
        missing = [n for n in args.names if n not in CHECKS_BY_NAME]
        if missing:
            sys.exit(f"unknown check(s): {', '.join(missing)}\n"
                     f"available: {', '.join(CHECKS_BY_NAME)}")
        return [CHECKS_BY_NAME[n] for n in args.names]
    sel = CHECKS
    if args.group:
        sel = [c for c in sel if c.group == args.group]
    if args.tier:
        sel = [c for c in sel if c.tier == args.tier]
    return sel


def _run_one(check, extra: list[str]) -> tuple[int, str]:
    """Run a check as a subprocess under its interpreter; save + return (code, tail)."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    r = subprocess.run([_interp(check), "-m", check.module, *check.args, *extra],
                       cwd=str(REPO), capture_output=True, text=True)
    log = RESULTS / f"{check.name}.log"
    log.write_text(r.stdout + ("\n[stderr]\n" + r.stderr if r.stderr.strip() else "")
                   + f"\nexit={r.returncode}\n")
    lines = r.stderr.strip().splitlines() if r.returncode not in (0, 2) and r.stderr.strip() else r.stdout.strip().splitlines()
    tail = (lines or [""])[-1]
    return r.returncode, tail


def main() -> int:
    ap = argparse.ArgumentParser(prog="evaluation", description="run the verification battery")
    ap.add_argument("names", nargs="*", help="specific check name(s) to run")
    ap.add_argument("--all", action="store_true", help="run every check (default)")
    ap.add_argument("--group", help="fold | correctness | formal | generality | emit")
    ap.add_argument("--tier", help="preservation | evaluation")
    ap.add_argument("--list", action="store_true", help="list checks and exit")
    ap.add_argument("--pass", dest="passthru", default="",
                    help="args forwarded verbatim to each check (e.g. a sample count)")
    args = ap.parse_args()

    if args.list:
        print(f"{'check':22} {'tier':13} {'group':11} {'interp':12} needs")
        for c in CHECKS:
            print(f"{c.name:22} {c.tier:13} {c.group:11} {c.interp:12} {','.join(c.needs)}")
        return 0

    checks = _select(args)
    extra = args.passthru.split() if args.passthru else []
    print(f"running {len(checks)} check(s)  [heterograph={Path(HETERO_PY).name}  "
          f"alkaid={'ok' if Path(ALKAID_PY).exists() else 'MISSING'}]\n")

    results = []
    for c in checks:
        print(f"  {c.name:22} ({c.interp}) ...", end="", flush=True)
        code, tail = _run_one(c, extra)
        results.append((c, code))
        print(f"\r  {c.name:22} {_VERDICT.get(code, f'ERR{code}'):5}  {tail[:80]}")

    n_pass = sum(1 for _, c in results if c == 0)
    n_fail = sum(1 for _, c in results if c not in (0, 2))
    n_skip = sum(1 for _, c in results if c == 2)
    print(f"\n== {n_pass} passed, {n_fail} failed, {n_skip} skipped "
          f"({len(results)} total) ==  logs -> {RESULTS.relative_to(REPO)}/")
    return 1 if n_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
