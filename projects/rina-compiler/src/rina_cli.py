"""Compile an extracted quantised model to Verilog with RINA."""

import argparse
from pathlib import Path

from loom.core import Workbench
from compiler_pipeline import CompilerPipeline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="directory containing graph.json and kernels.npz")
    parser.add_argument("--emit", choices=("alkaid", "spec", "sketch"), default="alkaid",
                        help="functional Alkaid emitter, JEDI spec emitter, or structural sketch")
    parser.add_argument("--fold-factor", type=int, default=1)
    parser.add_argument("--qint-profile", choices=("learned", "proxy"), default="learned")
    parser.add_argument("--output", type=Path, help="write the generated top-level Verilog here")
    args = parser.parse_args()
    runner = Workbench(CompilerPipeline, flow_kwargs={
        "emit": args.emit, "fold_factor": args.fold_factor, "qint_profile": args.qint_profile,
    })
    result = runner.run(args.model)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(result.output, encoding="utf-8")
        print(f"Wrote {args.output}")
    else:
        print(result.output)


if __name__ == "__main__":
    main()
