# Verification harness — corrected design

Synthesized from 11 per-script behavior contracts and hardened by 3 adversarial
critiques (behavior-preservation / import-safety / integration). Full machine
record in `BLUEPRINT.json`. This doc is the actionable spec + the fixes the
review forced.

## Two tiers (confirmed correct for all 11)

- **preservation/** — model-free equivalence (fold≡spatial, RTL≡reference,
  numpy-oracle). Lives with the compiler; gets an opt-in in-band `--verify`.
  Checks: `fold_equiv`, `fold_network`, `fold_scale`, `fold_synthetic`,
  `carve_emit`, `fold_transformer`.
- **evaluation/** — model-anchored (bit-exact vs trained Keras gold), out-of-band.
  Checks: `correctness`, `correctness_py`, `rtl`, `fold_network_keras`,
  `fold_network_da`.

`evaluation/` imports `preservation/harness.py`. Both stay import-safe in **both**
venvs because `harness.py`'s module scope is **stdlib + numpy only** — every
keras/hgq/alkaid/ir/fold import is lazy, inside the function that needs it.
(`preservation/__init__.py` is a bare docstring, so importing `harness` does NOT
pull `structural.py`'s heterograph import.)

## harness.py API (the shared surface)

Env/exit: `require(*tools)`, `guard_main(fn)` (EnvUnavailable→2, Degenerate/
AssertionError→1, else return). Sim: `verilate()`, `render_harness(drive,out_mode,
n_passes,bcast,…)`, `SIM_PRELUDE`, `run_sim()→SimResult`, `serialize_stdin()`,
`pack_lane()`, `decode_fields(out_sh fork)`. Metrics: `qint_frac`, `qint_signed`,
`compare()` (exact float64 `==`), `fold_invariant()`, `assert_varied()`. Gold/
backends: `keras_gold()`, `rtlmodel_predict()`, `comblogic_eval()`, `run_bmc()`,
`bmc_miter()`. Data: `load_folded_graph()`, `idempotent_samples()`,
`ongrid_samples()`, per-op grid generator (carve).

C++ drive shapes: **lane_stream** (multipass FSM; covers fold_network/scale/
synthetic/keras/da via out_mode ∈ fnv_uniform|fnv_reduce|field_slice) and
**flat_donepoll** (transformer/linformer). Plus **formal BMC** (fold_equiv) and
two **no-C++** backends (RTLModel ctypes; CombLogic eval).

## Blockers the review caught (must fix in the port)

1. **alkaid probe must be cross-venv subprocess, not `find_spec`.** In heterograph
   `find_spec('alkaid')` is False even though the alkaid venv works. `require()`
   special-cases `alkaid` → reuse `AlkaidEmitter.available()` (subprocess
   `[alkaid_python,'-c','import alkaid']`), driven by the check's interpreter tag.
2. **`rtlmodel_predict`/`comblogic_eval` need a subprocess mode** (like
   `keras_gold`). Their heterograph callers — `carve_emit`, the transformer
   CombLogic oracle, the in-band `--verify=rtlref` — must bridge to the alkaid
   venv via subprocess (an alkaid-python entry replacing the deleted
   `rtl_probe.py`). Never import `alkaid.*` in-process from heterograph.
3. **`structural.py` is heterograph-only** (imports `heterograph`, `ir.framework`
   at module scope). It is NOT a universal floor — do not use it as an
   alkaid-side degrade target; document it as the heterograph structural check.
4. **`assert_varied` is opt-in, not mandatory.** `fold_network`/`fold_scale`/
   `fold_synthetic` have the non-degeneracy guard; `transformer` and `carve_emit`
   deliberately do NOT — forcing it there can flip a legitimate PASS→FAIL on a
   saturating untrained model. Only enable it where the original had it.
5. **`run_bmc` PROVEN = literal `"DONE (PASS" in stdout`** (sby returncode
   ignored, matching legacy). z3/yosys-absent → SKIP (exit 2), not FAIL.
6. **Data paths.** All 11 resolve data via `HERE = Path(__file__).parent`. Moving
   files out of `bench/` repoints `models/`, `graph_p8x3f/`, `graph_linformer/`
   to the wrong dir. Ported checks take an explicit bench anchor (a `BENCH_ROOT`
   constant / `targets.py` entry / `--graph-dir` arg), never `__file__`-relative.
7. **`keras_gold(mode='auto')` must probe hgq**, not just keras (keras imports in
   heterograph but hgq does not, and model load needs hgq). Pin per-check batch
   (correctness_py=1024, correctness/rtl=2048, keras/da=1024).

## In-band `--verify` (deferred — sharpest edges)

Hooks `emit_rtl.py` after `emit_folded_network(...)` / `emitter.emit(...)`. Bare
`--verify` = model-free fold-invariance smoke (re-emit P=N ref + emitted P, small
ns). Open decisions before building it:

- **Gate-by-default?** Review argues bare `--verify` should FAIL the build on
  mismatch (today's proposal warns + exits 0). Recommend: gate by default, add
  `--verify=warn` opt-out.
- **Thread `optimize/cmvm/neurons_per_step`** through the re-emit, and reuse the
  already-emitted `meta['verilog']` for the emitted-P leg — else it verifies a
  baseline while shipping the DA-optimized design unverified.
- **Pipelined (II>0) and `--fold-neurons` WIP paths** need explicit handling
  (skip/struct-only), not the II=0 CombLogic assumption.

## Report-only vs gated (judgment call)

`correctness`/`correctness_py`/`rtl`/`fold_network_keras` today `return 0`
regardless (mismatch only in JSON). Adding `assert exact==1.0` strengthens them
but changes the exit-code contract. Recommend: keep the JSON schema/filenames,
add the assert, and offer `--report-only` to reproduce legacy exit-0.

## fold_network_da tier (judgment call)

It welds a model-free claim (DA + padded-P fold-invariance) to the keras gate.
Recommend extracting the DA fold-invariance half into a preservation check (or an
in-band `--verify=fold` with optimize=True + non-dividing P) so DA+pad
fold-invariance is verifiable without a checkpoint.

## Out of scope

The two neuron-tail WIP scripts (`verify_fold_neurons_tail`, `sweep_…`) stay in
bench — they're another session's active work and add a *third* C++ drive shape
(word-load `x_in[k]`) not covered here.
