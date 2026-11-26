# graphite verification

One harness underneath every correctness/fold-invariance check, split into two
tiers by what they need:

| Tier | Question | Needs | Lives in |
|---|---|---|---|
| **preservation** | did the transform preserve semantics? | the design in hand only | `preservation/` (+ in-band `emit_rtl --verify`) |
| **evaluation** | how does it do vs the real model? | trained Keras gold | `evaluation/` (this dir) |

Everything is built on **`preservation/harness.py`** — the shared module (Verilator
build + C++ sim templates, SymbiYosys BMC, the Keras/Alkaid subprocess bridges,
bit-packing/decode, metrics + verdicts). It imports cleanly in **both** the alkaid
venv and the heterograph env (module scope is stdlib + numpy only; every
keras/hgq/alkaid/graphite import is lazy), because a single run often spans both
stacks — the checks bridge to whichever interpreter they need by subprocess.

## Run it

The venvs live outside the repo, so the interpreters are named in the `Makefile`.
The driver launches under heterograph and shells out to the alkaid venv itself:

```bash
cd evaluation
make all             # the whole battery
make preservation    # model-free tier
make evaluation      # model-anchored tier (vs trained Keras)
make fold            # the fold-invariance group
make correctness     # bit-exact-vs-Keras group
make formal          # SymbiYosys BMC (needs oss-cad-suite sourced)
make rtl             # a single check by name
make list
```

Or directly (from the repo root, heterograph python):

```bash
python -m evaluation --all
python -m evaluation --group fold
python -m evaluation fold_synthetic rtl        # by name
python -m evaluation --list
```

Each check is **also runnable standalone** and returns the shared exit code
(`0` pass / `1` fail / `2` skip-env-missing), e.g.
`python -m preservation.fold_synthetic` or
`~/.venvs/alkaid/bin/python -m evaluation.rtl`. The driver aggregates to one
summary + exit code (nonzero iff any check *failed* — skips never fail) and saves
full per-check output under `results/<name>.log`.

## The checks

**preservation** (model-free):
- `fold_synthetic` — synthetic models vs an exact numpy oracle + fold-invariance
- `fold_network` — whole folded JEDI net, fold-invariant across factors (incl. padded)
- `fold_scale` — real-kernel interaction block, fold-invariant at 4096 samples (incl. padded)
- `fold_transformer` — transformer / Linformer, spatial(f1) ≡ folded(f4)
- `fold_equiv` — SymbiYosys BMC: folded ≡ spatial for **all** inputs (formal)
- `carve_emit` — carved per-lane kernels: RTL ≡ ALIR reference interpreter

**evaluation** (vs trained Keras gold, JEDI p8×3f):
- `correctness` — comb 3-way: Keras ≡ Alkaid ≡ Graphite
- `correctness_py` — Graphite ≡ Keras via the ALIR reference interpreter
- `rtl` — emitted Verilog ≡ Keras under Verilator
- `fold_network_keras` — shipped folded net ≡ Keras + fold-invariance
- `fold_network_da` — DA-optimized (multiplierless) folded net ≡ Keras + fold-invariance

`targets.py` is the model + check registry (bench data paths, per-check tier /
group / interpreter). `results/` holds the stored per-config outputs (see
`results/README.md`). Design rationale + the adversarial review that shaped the
harness: `../DESIGN.md`.

## In-band `--verify`

The compiler self-checks after RTL emit (opt-in, model-free — the preservation
tier run in-band):

```bash
python bench/jedi_linear_official/emit_rtl.py graph_p8x3f --fold 2 --verify
python bench/jedi_linear_official/emit_rtl.py graph_p8x3f --fold 2 --optimize --verify
```

On a folded emit, `--verify` re-emits a spatial P=N reference **with the same
optimize/cmvm** and checks the shipped design is fold-invariant against it (bare
`--verify` **gates** — fails the build on a mismatch; `--verify=warn` only warns).
It skips cleanly when a tool is missing, the design is already spatial, or the
`--fold-neurons` tail-tiling WIP is active. The unrolled emit's structural
invariants already run inside the Op→Arch→RTL lowerings.

## Out of scope

`bench/jedi_linear_official/verify_fold_neurons_tail.py` / `sweep_fold_neurons_tail.py`
(the neuron-tiling gate) stay in `bench/` — active work on a separate branch, and
they use a third C++ drive shape the harness does not yet cover.
