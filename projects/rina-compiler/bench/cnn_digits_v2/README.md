# cnn_digits_v2 — overflow-safe variant for the full-DA FPGA fit

The same trained checkpoint as [`bench/cnn_digits`](../cnn_digits/README.md)
(identical weights, kernel/bias quantizers, frac bits, signedness) with the
INT BITS of three learned activation quantizers (`layer.iq`) widened so they
can never overflow their producers' ranges. No retraining.

**Why.** v1's learned activation quantizers are narrower than their
producers' true ranges, so they WRAP at runtime (HGQ `overflow_mode='WRAP'`).
Faithful — but Alkaid's `optimize()` mis-wraps overflowing Quantizes
(OQ-da-002, [docs/alkaid-upstream-issues.md](../../docs/alkaid-upstream-issues.md)
issue 2), so graphite's guard quarantines every kernel containing one onto
the baseline **multiplier** emit, and the multipliers blow the ECP5's DSP
budget (v1 measured 214–472 MULT18 vs 156 available, `bench/fpga_fit_data/`).
Widening int bits removes the hazard; the function changes ONLY on inputs
that would have wrapped.

## Widenings applied (per channel: `i_c <- max(i_c_learned, target)`)

| layer | iq granularity | k (unchanged) | f (unchanged) | i v1 | i v2 | driven by |
|-------|----------------|---------------|---------------|------|------|-----------|
| conv1 | per element (1,8,8,1) | 1 | 4–5 | −5…1 | −5…1 (untouched) | — |
| pool  | per channel (4) | 1 | 5 | [2,2,2,3] | [6,6,6,6] | scan round 1 |
| conv2 | per channel (4) | 1 | 4 | [2,2,2,3] | [6,6,6,6] | scan rounds 1–2 |
| head  | per tensor (1)  | 1 | 4 | [4] | [14] | scan rounds 1–3 (→9) + carve-safe round (→14) |

Scan-round trail, artifact certifications, and the emit verification are in
`out/scan_final.json` in the original research workspace (not included here). Summary:

- Rounds 1–4 iterate `bench/cnn_digits/widen_scan.py` to its fixpoint
  (`pool 6, conv2 6, head 9`). Later rounds' `needed_i` grow because widened
  upstream boxes stop clipping the tracked ranges.
- **Round 5 (carve-safe):** with `head=9` the emitter's per-kernel guard
  still quarantined the head block — its Gather-cut input is declared at
  conv2's accumulator ENVELOPE (s13.16, ±8192) with no interval
  continuation, and the head kernel is the DSP-dominant one (320 multiplier
  cells). `head_i = acc_i + 1 = 14` covers RND of the declared box; the +1
  absorbs the half-LSB pre-add landing exactly on 2^13. A graphite-side fix
  (interval continuation through Gather cuts) would let head relax to 9.
- **`widen_scan` does NOT exit 0 on the final graph, by design.** The two
  residual entries are certified non-hazards (see `out/scan_final.json`):
  `conv1` is flagged against the importer's ASSUMED s8.8 Input qint (±256 —
  a phantom range: data lives in [0,1], inputs sit on conv1's own grid, and
  conv1's iq is emitted as the multiplier-free block u1); `pool`'s 14
  scalars are lowering-created interval-hugging boxes where the RND
  half-add overshoots by < 1 LSB and the subsequent floor provably lands
  back inside — invariant under any checkpoint widening.

## Results

| check | v1 | v2 |
|-------|----|----|
| test accuracy (360-digit `idx_test`) | 0.941667 | **0.941667** (delta **0.0**; logits bit-identical on all 360 — no test digit ever hit a wrapping activation) |
| trace-check (a) Alkaid CombLogic vs `model.predict`, 32 grid + 32 test inputs | 0.0 / 0.0 | **0.0 / 0.0** |
| trace-check (c) dump replay vs `model.predict` | 0.0 / 0.0 | **0.0 / 0.0** |
| Alkaid predicted LUTs (trace, informational) | 24,661 | 25,135 (+1.9%) |
| folded DA emit, oracle vs Keras (256 samples, f1 + f4) | — | **256/256 bit-exact, fold-invariant, PASS** |
| multiplier cells in emitted design (f1 = f4) | 356 (g0s0 36 + u0 320) | **0** — every multiplier-bearing kernel DA-optimizes; expected MULT18 = 0 (vs v1's measured 214–472) |

Remaining quarantined kernels (`u1` = conv1 iq, `g1s0` = pool max) contain
zero multipliers; their baseline emit reproduces HGQ wrap semantics exactly.

## Files

- `models/cnn_digits_v2.keras` — the patched checkpoint.
- `make_v2.py` — reproducible one-shot patcher (v1 → final v2), including the
  hgq 0.1.9 mechanism notes (`layer.iq.quantizer._i` raw-weight assign).
- `graph/` — extraction dump of v2 (same contract as v1).
- `eval_accuracy.py`, `kif_audit.py` — the validation scripts.
- `out/trace_check.json`, `out/accuracy.json`, `out/kif_audit.json`,
  `out/scan_final.json`, `out/make_v2.json`, `out/fold_cnn_da/result.json`.
- `train_cnn.py`, `extract_graph.py`, `trace_check.py` — v1 references
  (trace_check retargeted at v2; the extractor is invoked from v1 by path).

## Regeneration

```sh
# 1. patch the checkpoint (alkaid venv)
~/.venvs/alkaid/bin/python bench/cnn_digits_v2/make_v2.py

# 2. extract the graph (alkaid venv; reuses the v1 extractor)
~/.venvs/alkaid/bin/python bench/cnn_digits/extract_graph.py \
    bench/cnn_digits_v2/models/cnn_digits_v2.keras bench/cnn_digits_v2/graph

# 3. wrap scan (heterograph env; exits 1 with exactly the two certified
#    artifact entries — see out/scan_final.json)
/Users/Aru/anaconda3/envs/heterograph/bin/python \
    bench/cnn_digits/widen_scan.py bench/cnn_digits_v2/graph

# 4. validations (alkaid venv)
~/.venvs/alkaid/bin/python bench/cnn_digits_v2/trace_check.py
~/.venvs/alkaid/bin/python bench/cnn_digits_v2/eval_accuracy.py
~/.venvs/alkaid/bin/python bench/cnn_digits_v2/kif_audit.py

# 5. folded DA emit + Verilator oracle (heterograph env)
/Users/Aru/anaconda3/envs/heterograph/bin/python \
    -m evaluation.fold_cnn_keras 256 4 cnn_digits_v2 da
```
