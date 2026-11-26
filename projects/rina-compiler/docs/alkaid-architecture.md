# Alkaid — architecture notes

What's under the hood of [Alkaid](https://github.com/calad0i/alkaid). Companion to [`alkaid-usage.md`](alkaid-usage.md). The goal here is **a graphite-relevant view of Alkaid's internals** — what the ALIR IR carries, how the tracer, optimiser, and codegen behave, and which abstractions graphite needs to interoperate with (the ALIR ↔ Arch-IR bridge).

This is a working summary derived from reading the calad0i/alkaid source (v0.7.x), the FPL '26 paper, and the Sphinx docs.

## Position in the ecosystem

| Tool | Approach | Op surface | Cross-vendor | Compile time |
|---|---|---|---|---|
| hls4ml | Template-based per-layer | Closed (curated layers) | AMD only | Hours (HLS) |
| FINN | Template-based, BNN-focused | Closed | AMD only | Hours |
| fpgaConvNet | Template-based | Closed | AMD only | Hours |
| **Alkaid** | Compiler with arithmetic-centric SSA IR | Open (13 primitives + plugins) | AMD + Intel | Seconds–minute |
| graphite | Scheduling/folding layer above Alkaid | (uses Alkaid as kernel-generator) | (inherits Alkaid's) | depends on schedule DSE |

The Alkaid paper's stake: **template-based → compiler-based** for this domain, with bit-exact correctness preserved across optimisations (no implicit quantization, all bit-manipulation in op semantics).

## ALIR — Alkaid Low-Level IR

The headline contribution. SSA, fixed-point, **heterogeneous bitwidth**, arithmetic-centric.

### Op surface — 13 primitives

| Opcode | Mnemonic | Semantics |
|---|---|---|
| -2 | NEG | Two's complement negate of source |
| -1 | READ | Read input (no op in C++; bookkeeping) |
| 0 | ADD | `port0 + port1 << data` (shift-and-add) |
| 1 | SUB | `port0 − port1 << data` |
| 2 | RELU | `max(0, port0)` with optional drop bits |
| 3 | QUANT | Quantize `port0` to a target `qint` (signed, int_bits, frac_bits) |
| 4 | CADD | Add a fixed constant to `port0` |
| 5 | CONST | Emit a constant (data carries the value) |
| 6 | MUX | `data` packs `(condition_index, shift)`; selects between two sources |
| 7 | MUL | `port0 × port1` |
| 8 | LOOKUP | Arbitrary unary mapping via logic LUT decomposition |
| 9 | UNARY | Bitwise NOT, reduce-OR, reduce-AND |
| 10 | BINARY | AND/OR/XOR — `data` packs `(subop, reserved, shift)` |

Conspicuously absent: explicit cast / extend / concatenate. Those are **implicit in op semantics**, encoded in the `qint = (signed, int_bits, frac_bits)` of each result. That's the IR's central design choice — preserves arithmetic structure across the whole IR, which is what enables affine-arithmetic bitwidth inference (see below).

(Compare with XLS IR, where everything is bitvector primitives — bitwidth inference on top of that requires recovering the arithmetic structure that ALIR never loses.)

### Structural form

ALIR is a **flat `list[Op]`** with integer back-references. Each `Op` is a 7-tuple `(id0, id1, opcode, data, qint, latency, cost)`:

- `id0`, `id1` — operand indices into the same buffer (back-references only, enforcing causality)
- `opcode` — one of the 13 above
- `data` — opcode-specific packed int64 (constant value for CONST, shift for ADD/SUB/CADD, packed fields for MUX/BINARY/LOOKUP)
- `qint` — output's fixed-point format
- `latency`, `cost` — outputs of the analytical perf model (filled by `surrogate` pass)

No Python object overhead per op, trivial serialisation to int32 bytecode for the C++ interpreter, and round-trippable to JSON.

**Engineering trade-off:** speed and serialisability favour the flat buffer; on the safety side, there's no per-op schema validation. The only correctness check is causality (`tracer.py:93`). A buggy pass that emits malformed Ops gets caught at codegen, not at IR construction. (Graphite addresses this with Pydantic schemas per vertex — but graphite is not a runtime compiler, so it can afford the validation overhead.)

### Inspiration

ALIR generalises **DAIS** — the IR from [da4ml](https://github.com/calad0i/da4ml) (Sun et al., TRETS '25). DAIS is CMVM-only (multipliers + add trees + constants); ALIR broadens to selection (MUX), tables (LOOKUP), boolean ops (UNARY/BINARY), and quantization. graphite's Arch-IR is also DAIS-flavoured and is the natural interoperability point with Alkaid's ALIR.

## Bitwidth inference — affine arithmetic

The "10–25% LUT reduction over hls4ml" claim depends on **affine-arithmetic interval propagation**, implemented in `trace/affine_interval.py`.

The key abstraction is `AffineInterval` — a sum of named-atom intervals plus a bias, with addition, negation, and scalar multiplication. Each atom is UUID-keyed, so when an input `x` appears twice, `x − x = 0` exactly (not `[a−b, b−a]` as standard interval arithmetic would give). That's what tightens the bounds beyond what hls4ml does.

Limitations:

- **No affine × affine multiplication.** `__mul__` asserts the other operand is `int | float`. Correct (the product of two affines is quadratic and doesn't stay affine), but it means `Mul(x, y)` with both variables falls back to standard interval arithmetic and loses the bound tightening. In practice this is rare after `da4ml+` runs — most variable muls are turned into shift-add chains with constants.
- **`get_lsb_loc` from the C++ extension.** Hot path; not visible from Python. The Python wrapper trusts the native impl.

When a value's interval can't be tightened by affine propagation, the tracer falls back to standard interval arithmetic — the bits-wasted cost shows up in downstream LUT count.

## The tracing flow

```
User Python (NumPy + FVArrayInput) ──┐
                                     │   replay
                                     ▼
                             FVariable expression
                                     │
              [da4ml+ CMVM, H(k)+ODP SCM, affine-arith all run here]
                                     │
                                     ▼
                           tracer.trace() — gather + topo-order
                                     │
                                     ▼
                                 ALIR (list[Op])
                                     │
                                     ▼
                  optimize() — convergent fixpoint loop
                                     │
                                     ▼
                            comb : CombLogic
                                     │
                          ┌──────────┼──────────┐
                          ▼          ▼          ▼
                     RTL codegen  HLS codegen  XLS codegen
```

### Frontend — symbolic replay

The user's kernel runs **on a symbolic `FVArray`** (in `trace/fixed_variable_array.py`) instead of a numpy array. Each operation builds a `FVariable` expression node carrying the operation type, operands, and computed bitwidth bounds. No IR is materialised yet — this is an expression graph.

**Bit-exact, no implicit quantization.** Every value entering a non-trivial op must already be `quantize(...)`-d. The frontend refuses to insert implicit quantize ops, on the grounds that doing so silently can produce incorrect models (rounding can move the loss landscape) or unsynthesisable hardware (uncontrolled bitwidth growth). The user-surface for "you forgot a quantize" is currently terse — affine-arithmetic explodes the bounds and codegen produces wide buses or fails.

Three trace-time optimisations fire here:

- **`da4ml+`** (CMVM optimisation) — C++ reimplementation of [da4ml](https://github.com/calad0i/da4ml). For every constant-matrix-vector multiply, finds an optimised shift-add network via graph decomposition + cost-aware CSE. 2.5–3× faster than the original Python da4ml on equivalent problems.
- **Affine-arithmetic propagation** — tracks intervals through the expression graph; provides tighter bounds than da4ml's vanilla interval arithmetic.
- **H(k)+ODP SCM** — single-constant multiplication optimisation. Replaces `c * x` with a small shift-add tree.

### `tracer.trace(inputs, outputs)`

Once the expression graph is built, `trace()` walks it from outputs back to inputs and emits ops in topological order. The match statement in `_trace()` is explicit and exhaustive — adding a new op type requires exactly one case.

One clever optimisation: the `_factor` field on each `FVariable` is a signed scalar coefficient. Negation is lazy — the tracer emits a NEG op right after the source when negative consumers exist (`needs_negative()`), and consumers that read a `_factor < 0` source bump their index by +1 to read the NEG. Reduces redundant NEG ops in the IR.

(Hazard: a maintainer adding a new op who forgets the `+1` index bump will produce correctness bugs that only surface at codegen. The convention is inline-commented but easy to miss.)

**What the tracer does NOT preserve: provenance.** `FVariable._from` records source FVariables during expression construction, but the resulting `Op` records carry no link back. After optimisation (CSE in particular) two ops that originated from different source layers may be merged — the link to the original Keras layer is lost. (This is the differentiator graphite exploits with its `provenance: int` field on every IR vertex.)

## Optimisation passes (`trace/passes/`)

The post-trace optimisation loop in `optimize()`:

```
loop until fixed point (max 3 outer iterations):
  _fast_optimize:
    canonicalize     # constant folding via op execution + CADD ↔ ADD canonicalisation
    DCE              # dead code elim
    CSE              # common subexpression elim
    DCE
    null_quant_elim  # quantize(quantize) collapse, double-NOT elimination
    DCE
  canonical_sort     # lexicographic op reordering for determinism
  _retrace           # (if enabled) re-execute on symbolic inputs to pick up tighter affine bounds
```

After the loop, `add_surrogate` annotates each op with the perf-model's predicted LUT cost and latency, then `topo_bandwidth_sort` reorders for minimal live-buffer pressure (variables in flight at any depth) before codegen.

Notable details:

- **`canonicalize` does constant folding by executing the op.** When all operands are CONST (opcode 5), `comb.exec_op(op, fake_buf, None)` literally runs the op on Python floats. The result is a new CONST op. This is the right way to const-eval — alternatives duplicate semantics across passes.
- **CSE keys on `(id0, id1, opcode, data)` for most ops, full 7-tuple for QUANT/CADD/CONST.** Duplicates that differ only on cost/latency annotations get merged; ops where `data` carries the semantic payload (constants, quant qints) keep their distinct annotations.
- **`null_quant_elim` handles double-NOT** (opcode 9 with `data == 0`). Niche but a real win on networks where Tilelite reductions produce these.
- **`canonical_sort` uses `np.lexsort` on a 7-column key including floating-point latency.** Stable / deterministic in normal use but the key can flip on epsilon differences if the surrogate produces tiny float variations.
- **`_retrace` is genuinely clever.** After a round of structural changes (CSE merges, DCE removals, sort), it re-executes the CombLogic on symbolic inputs (`comb(inp, quantize=False)`) and re-traces. This picks up tighter affine bounds that emerged from the restructuring. Bounded — ~1 retrace per outer iteration.

## Performance model (`surrogate.py`)

White-box analytical model matching Table I of the paper exactly. Empirical constants:

- `a=0.025`, `b=1.09` — used in shift-adders and quantize cost
- `c=0.36`, `d=0.30` — appear in MUX cost (`0.5 − 0.36 · sf`)
- `e=0.666` — RELU
- `h=0.15` — binary bitops via `2 · y / LUT_Y · 2^(LUT_Y − LUT_X)` with `LUT_Y=5, LUT_X=6`

The LOOKUP cost is the most involved: a recursive table-decomposition algorithm (Algorithm 1 in the paper) bottoming out at 2⁶ for LUT6 on UltraScale+. The top level is exhaustive (`for ax in range(d)`), the lower levels are greedy (picks the axis with the most identical halves). For `bw_in > LUT_X + 6` it short-circuits to a fast `⌈0.7 · 2^(bw_in − LUT_X)⌉` estimate.

CADD has a smart "absorption" rule: `_cadd_consumer_width` checks whether the CADD's output is consumed by an `{ADD, SUB, MUX}` op (opcodes 0, 1, 6) — if so, the CADD adds half-adder cost; otherwise it's "absorbed" into the consumer at zero LUT cost.

**Validation reported in the paper:** 2,410 designs across MLPs, GNNs, transformers, sorting networks. <10% LUT error and <20% latency error vs Vivado 2025.1 post-route. Error spikes on JEDI-Net designs from cross-SLR routing congestion (the model doesn't see floorplanning).

## Backends (`codegen/`)

### RTL — verilog and vhdl

Both flavours use a **parameterised cell library**. Each op emits one instance of a parameterised cell (`shift_adder`, `multiplier`, `negative`, `mux`, `lookup_table`, `binop`); cell parameters are widths, shifts, and packed sub-opcodes. The generated Verilog is standard structural code that Vivado/Quartus see as ordinary modules with width-parameterised primitives.

The pipeline wrapper (`codegen/rtl/verilog/pipeline.py`) is small — 57 lines: stage_inp regs, stage_out wires, one sequential always block. The combinational logic per stage is a separate `comb_logic_gen` call. Auto-staging is driven by `latency_cutoff` (max combinational latency per stage) or explicit `n_stages`.

**Pipelining lives in codegen, not in the IR.** This is one of the gaps graphite addresses: there's no IR-level representation of cycle assignment or stage boundaries in Alkaid today. They're decided at codegen time, after optimisation. For larger models needing time-multiplexed inference, this needs lifting up the stack.

`io_wrapper.py` handles heterogeneous bitwidths at module boundaries — inputs get packed (no per-input padding) but internal `model_inp[i0:i1]` reads use sign-extension where needed.

**Single implicit clock.** No CDC support. Not a problem for CMS L1T (single 40 MHz domain) but limits applicability.

### HLS — vitis / hlslib / oneapi

Header-only C++ output using the appropriate fixed-point types (`ap_types` for Vitis, `ac_types` for hlslib/Intel, oneAPI DPC++ types). Only `CombLogic` is supported — no Pipeline. The intent is to slot Alkaid kernels into a larger HLS design where the surrounding `II` and resource-sharing decisions are made by Vitis HLS / Intel HLS.

### XLS — experimental

Translates ALIR to **XLS IR** via the `libxls` C binding (through `xls-python`). Exposed via `XLSModel` — `.jit()` for JIT execution, `.predict(data)` for batched inference, `.compile(path)` for XLS-emitted Verilog.

**This is the integration point gestured at in the Alkaid paper's future-work paragraph** — XLS provides scheduling, processing-element reuse, and throughput-area trade-offs that Alkaid currently lacks. The XLS backend exists; the *combined flow* (Alkaid kernels orchestrated by XLS) does not, and is exactly graphite's target.

## C++ / Python boundary

Alkaid is "Python 70% / C++ 23%" by line count, but the boundary is sharp:

| In Python | In C++ |
|---|---|
| Frontend: `FVariable` expression graph, `FVArray` tensor wrapper, all op constructors | `_binary.alir` — ALIR interpreter (executes ops natively for bit-exact `comb.predict(data)`) |
| Tracer + all optimisation passes | `_binary.cmvm` — `cmvm_solve` (the CMVM optimisation core) + `get_lsb_loc`, `overlap_counts` helpers |
| Codegen (text emission) | (codegen is pure-Python text generation) |
| Pydantic-equivalent: structural duck typing on `Op` tuples | — |

The `_binary/` subdir is the import facade — `from alkaid._binary import alir, cmvm` exposes only what Python consumers need. The C++ is built via meson with subprojects pulling in nanobind, nlohmann_json, xsimd, xtensor, xtl.

## Plugin system (`docs/plugin.md`)

Two-level extensibility:

- **Top-level plugins** (`alir_tracer.plugins` entry-point group) — whole frameworks. Built-ins: `keras`, `torch`, `alkaid` (the native NumPy-style tracer).
- **Second-level plugins** (`alkaid_keras`, `alkaid_torch` groups) — per-layer / per-op handlers within a top-level framework. Used for HGQ, PQuantML, torchlogix, hls4ml-integration, XGBoost.

The framework key is inferred from `type(model).__module__.split('.', 1)[0]` unless explicit `framework='...'` is given. (Robust for `keras.Model` and `torch.nn.Module` but fragile for wrapped/jit-script classes.)

Second-level handlers register via a `ReplayOperationBase` subclass with `handles = (LayerType,)`. The metaclass auto-registers into the registry, and the tracer dispatches on **exact class identity** (not isinstance — so subclasses don't inherit handlers).

**Caveat surfaced during the smoke test:** `hgq2 0.1.8` from PyPI ships HGQ layers but does NOT register the `alkaid_keras` entry point. This blocks `.keras` files containing HGQ layers from passing through `alkaid convert`. See [`alkaid-usage.md`](alkaid-usage.md) §Plugin gap.

## Implications for graphite

Concrete things graphite either reuses from Alkaid or addresses where Alkaid doesn't:

| Aspect | Alkaid | graphite |
|---|---|---|
| Combinational kernels | First-class — ALIR + da4ml+ + affine-arith + SCM + codegen | **Reused untouched** — preserves Alkaid's arithmetic-level optimisations per the paper's future-work paragraph |
| Bitwidth inference | Affine-arithmetic over named-atom intervals | Not duplicated — values traverse graphite carrying the qint Alkaid produced |
| Provenance | None (lost at CSE) | First-class `provenance: int` on every vertex; preserved across lowerings by invariant |
| Scheduling | Pipeline-stage assignment lives in codegen | First-class IR transformation (Sched-IR — see [`scheduler-demo.md`](scheduler-demo.md)) |
| PE binding / folding | None — fully unrolled combinational | Hardware-IR concern (deferred; future demo) |
| DSE over schedules | None | Above Sched-IR + Hardware-IR (deferred; future work) |
| Multi-IR introspection | Single flat ALIR with optional Sphinx dump | NN/Op/Arch/RTL Profiles with `report()` per level + click-through provenance |
| Cross-IR verification | Tests via bit-exact emulator | Preservation invariants on every Lowering + functional-equivalence check (planned) |

The ALIR ↔ Arch-IR bridge is the concrete interoperability point. graphite's Arch-IR is also DAIS-flavoured scalar SSA, so the translation is mostly a re-encoding of ops + qints with the graph topology preserved.

## Pointers

- **Paper:** `input/papers/alkaid-fpl26.pdf` in the original research wiki (not included here)
- **Repo:** [calad0i/alkaid](https://github.com/calad0i/alkaid)
- **Docs:** https://calad0i.github.io/alkaid/ (`alir.md`, `cmvm.md`, `plugin.md`, `status.md`)
- **Companion notes:** [`alkaid-usage.md`](alkaid-usage.md), [`scheduler-demo.md`](scheduler-demo.md)
- **Code-reading log** (more granular per-file findings): see `wiki/analyses/alkaid-code-review.md` in the research-wiki
