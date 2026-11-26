# JEDI-linear on Alkaid and Graphite

The JEDI-linear jet-tagging model run through **both** compilers, on the same
trained checkpoints:

- **Alkaid** (`run_official.py`) — fully-unrolled distributed-arithmetic backend.
  Reproduces the paper's Table I LUTs and validates bit-exactness. Part A below.
- **Graphite** (`demo_graphite_jedi.py`) — the folding / design-space layer that
  imports the *same* model and trades area for latency (fold factors), which a
  fully-unrolled flow cannot do. Part B below.

**Headline (p8×3f):** Alkaid = 129,752 LUTs fully-unrolled (measured, bit-exact);
Graphite folds the *same model* 154,730 → 77,905 LUTs (−50%) across fold factors
1→8 (calibrated estimate; +19% at fold-1 from documented proxies). Full write-up:
research-wiki draft *"Alkaid vs Graphite on JEDI-linear."*

Two Python environments are involved (they can't share one): **`~/.venvs/alkaid`**
(Alkaid 0.7.1 + hgq2 — loads the HGQ `.keras`) and the **`heterograph` conda env**
(Graphite runs here). Steps that touch the model use the alkaid venv; Graphite
steps use the heterograph env.

## Files

| File | Env | Role |
|---|---|---|
| `run_official.py` | alkaid | Part A: Alkaid fully-unrolled sweep → `out/` |
| `extract_graph.py` | alkaid | Part B step 1: dump real graph + quantised weights |
| `demo_graphite_jedi.py` | heterograph | Part B step 2: fold + compare to Alkaid |
| `emit_rtl.py` | heterograph | Part C: emit the model as Verilog; `--fold P` emits the folded sequential network |
| `python -m evaluation` (repo root) | mixed | Verification harness (was this dir's `verify_*.py`): correctness/fold-invariance checks — bit-exact vs Keras/Alkaid, SymbiYosys BMC for fold==spatial. `preservation/` (model-free) + `evaluation/` (vs Keras) tiers on one `preservation/harness.py`; also `emit_rtl … --verify` in-band |
| `verify_fold_neurons_tail.py` / `sweep_fold_neurons_tail.py` | heterograph (+ yosys) | Neuron-tiled tail (`--fold-neurons Q`): correctness gate on real weights / `synth_ecp5` area-vs-Q sweep |
| `parse_vivado_reports.py` | — | Parse Vivado post-route util/timing reports → comparison JSON |
| `CLOUD_VIVADO_RUNBOOK.md` | — | Step-by-step for running the Vivado build TCLs on a cloud/remote box |
| `models/` | — | 10 trained `.keras` checkpoints |
| `out/` | — | All stored results — see [Outputs](#outputs-out) below |

## Part A — Alkaid (fully-unrolled, measured)

Reproduces the LUT predictions from **JEDI-linear paper Table I** (Que, Sun et al.
FPT '25) by feeding the official trained `.keras` checkpoints through
`alkaid convert`. Predicted LUTs match the published post-route numbers
within 1.1–7.6% across all comparable variants; ALIR bit-exact equivalence
with the Keras source verified to zero mismatches over 655,360 samples per
variant.

```bash
# In ~/.venvs/alkaid with alkaid 0.7.1 + hgq2 >= 0.1.9
cd bench/jedi_linear_official
python run_official.py                  # 6 small variants, ~10 min on macOS arm64
JEDI_RUN_BIG=1 python run_official.py   # adds the 128p variants (~2h)
```

Override the model source with `JEDI_MODELS_ROOT=/path/to/official_models`
to use a fresh extraction of `official_models.tar.gz` from
[calad0i/JEDI-linear](https://github.com/calad0i/JEDI-linear).

## Part B — Graphite (folding the same model)

Two steps (two envs). Step 1 imports the *actual* branching model (per-particle
einsum layers + the `QSum` aggregate branch + the `QAdd` residual) and its
HGQ-quantised weights; step 2 folds it through Graphite and prints the
area↔latency design space next to Alkaid's measured result.

```bash
cd bench/jedi_linear_official
MODEL="models/3feat-perminv_p8_epoch=1087-acc=66.97%-val_acc=66.60%-EBOPs=170586.keras"

# Step 1 (alkaid venv): extract the real graph topology + quantised kernels
~/.venvs/alkaid/bin/python extract_graph.py "$MODEL" graph_p8x3f

# Step 2 (heterograph env): fold it, compare to Alkaid's measured 129,752 LUTs
<heterograph-python> demo_graphite_jedi.py graph_p8x3f 129752 16
```

Expected step-2 output (calibrated DA-solver LUTs):

```
factor | P | T | REAL LUTs | latency | II
   1   | 8 | 1 |  154,730  |   95    | 1     <- fully unrolled (Alkaid's regime)
   2   | 4 | 2 |  110,830  |   93    | 2
   4   | 2 | 4 |   88,880  |   97    | 4
   8   | 1 | 8 |   77,905  |  105    | 8     <- -50% area, +10 cycles
Alkaid (measured, fully-unrolled, bit-exact): 129,752 LUTs, latency 16
Graphite fold=1 vs Alkaid: ratio 1.19
```

**Honest caveats (also in the demo docstring):** Graphite's LUTs are
pre-place-and-route DA-solver estimates (Alkaid's are measured + bit-exact);
the +19% fold-1 gap is the documented residue of a fixed input-precision proxy
and no cross-graph subexpression sharing; and the **latency column is not
comparable to Alkaid's** — 95 is a schedule-length proxy, Alkaid's 16 is
pipeline depth. The LUT comparison is fair (identical model, imported 1:1);
the latency is meaningful only relative to itself (95 → 105 as folding grows).

`extract_graph.py` writes `graph_<tag>/graph.json` + `kernels.npz`
(gitignored — regenerable from the checkpoint; exception: `graph_p16x16f/` is
committed so heterograph-only users can run the fold pipeline on the 16-feature
variant without the alkaid-venv extraction step). Any of the 10 checkpoints in
`models/` works; pass its path as `$MODEL` and Alkaid's measured LUTs/latency
for that variant as the demo's args.

## Part C — Folded RTL emit + measured synthesis

Beyond the DA-solver estimate, the folded network can be emitted as real Verilog
and pushed through logic synthesis:

```bash
cd bench/jedi_linear_official
python emit_rtl.py graph_p8x3f --fold 8     # emit the folded sequential network (P lanes)
```

`emit_rtl.py --fold P` writes a self-contained `.v` for `P` lanes; the
verification harness (`python -m evaluation --group fold`, from the repo root)
proves it is bit-exact / fold-invariant against the Keras gold (and the
`fold_equiv` preservation check is a formal SymbiYosys BMC that folded == spatial
for all inputs); `emit_rtl … --verify` self-checks fold-invariance in-band. Running the emitted Verilog through
Yosys + nextpnr (Xilinx and ECP5, P=1..8) gives the **measured**
post-technology-mapping numbers recorded in
`out/folded_results.md` in the original research workspace (not included here).

These synthesis numbers are a *different measurement path* from Part B's
DA-solver LUT estimates and are **not directly comparable** — one is
post-mapping cell counts, the other pre-mapping Arch-IR estimates. See the
header of `folded_results.md` for the honest read (folding scales resources
along the expected trend; a clean device fit is not yet demonstrated).

A JSC-scale transformer block runs the same pipeline under
[`bench/transformer_jsc/`](../transformer_jsc/); the Alkaid-paper kernel
reproductions live under [`bench/alkaid_paper/`](../alkaid_paper/).

## Outputs (`out/`)

Storage policy (encoded in the repo `.gitignore`): **canonical artifacts are
tracked** — verdict JSONs, `metadata.json`, replayable `model/comb.json.gz`,
build TCLs, distilled result tables; **regenerable bulk is not** — per-op
Verilog `src/`, `sim/`, verilator builds, raw synth logs. Every ignored tree
regenerates with the single command listed here.

| Artifact | Generated by | What it is |
|---|---|---|
| `<variant>/` (7 dirs, e.g. `3feat-perminv_p8_acc66.97/`) | `run_official.py` (alkaid venv) | Part A per-checkpoint `alkaid convert`: `metadata.json` (predicted LUTs/latency), `mismatches.json` (bit-exact vs Keras, 0/655,360), `model/comb.json.gz` (optimized ALIR, replayable), Vivado/Quartus TCLs. `src/`+`sim/` ignored. NB `16feat-perminv_p128_acc82.31/` has **no** `mismatches.json` — the big variant's bit-exact verdict was never recorded (rerun with `JEDI_RUN_BIG=1` to produce it) |
| `results.json` / `results.md` / `run.log` | `run_official.py` (log tee'd manually) | Part A headline: paper-Table-I comparison (predicted LUTs within 1.1–7.6% of published post-route) |
| `correctness_p8x3f.json` / `correctness_py_p8x3f.json` / `correctness_rtl_p8x3f.json` | `python -m evaluation correctness` (N=256) / `correctness_py` (N=64) / `rtl` (N=4096, verilator) — repo root | Verdicts for the **unfolded** Graphite emit: exact-match 1.0, max\|err\| 0.0 vs the Keras gold at C++-interpreter, Python-reference, and RTL-simulation levels |
| `graphite_emit_p8x3f/` and `graphite_emit_p8x3f_pipe/` | `emit_rtl.py graph_p8x3f` (heterograph); `--latency-cutoff 5` for `_pipe` | Part C unfolded: Graphite-emitted Verilog RTL + Vitis HLS projects of the whole model. The `_pipe` metadata carries the Alkaid-`optimize()` result: **128,051 LUTs (0.99× of Alkaid's 129,752), 19 stages**. Tracked core only; `src/`+`sim/` ignored |
| `fold_network_keras_graph_p8x3f/result.json` | `python -m evaluation fold_network_keras` (heterograph + verilator) | **Folded-emit demo verdict**: the shipped folded emitter is bit-exact to the trained Keras model (exact-match 1.0, max\|err\| 0.0) and fold-invariant P8≡P2. The ~180 MB workspace around it is ignored |
| `fold_network_da/result.json` | `python -m evaluation fold_network_da` (heterograph + verilator) | **DA-optimization gate** (n=256): multiplierless shift-add kernels (`optimize=True`) change zero output bits — bit-exact vs Keras at P=8 AND fold-invariant P8≡P3-padded. Workspace ignored |
| `folded_results.md` | hand-distilled from the `graphite_folded_p*/` synth runs | Measured post-techmap numbers for the emitted folded Verilog: Yosys `synth_xilinx` cell counts P=1..8 and the ECP5 `synth_ecp5`+DA run — the flows and log names are recorded in its header |
| `graphite_folded_p1..p8/` | `emit_rtl.py graph_p8x3f --fold P` + ad-hoc yosys/nextpnr runs | The emitted folded networks + raw synthesis evidence (multi-GB) — **ignored**; `folded_results.md` is the committed distillation |

## Closing the loop on real silicon

Each `out/<variant>/` contains a `build_vivado_prj.tcl` ready to run on a
VU13P-capable Linux box (the part name is `xcvu13p-flga2577-2-e`, matching
the paper). Expected post-route numbers should land within ~10% of the
predicted LUTs in `results.md`.

## Provenance

Source checkpoints from [`calad0i/JEDI-linear`](https://github.com/calad0i/JEDI-linear),
specifically `official_models.tar.gz` — the artefact bundle used to produce
the published Table I numbers. Apache-2.0 licensed, included verbatim here
for reproducibility.
