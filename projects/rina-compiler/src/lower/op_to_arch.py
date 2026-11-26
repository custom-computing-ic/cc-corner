"""
Lowering: Op-IR -> Arch-IR (DAIS-flavored).

Scalar expansion. Each Op-IR tensor vertex becomes prod(shape) Arch-IR
scalar vertices. Tensor ops become structured collections of scalar ops:

  Const(role=input)  -> N Input vertices (one per element, buf_idx 0..N-1)
  Const(weight|bias) -> N Const vertices (placeholder value=0.0 for now)
  MatMul             -> per output scalar: K Muls + (K-1) AddSubs (chain reduction)
  ActMatMul          -> per output scalar: K Muls + (K-1) AddSubs, both mul
                        operands dynamic (attention Q·K^T / attn·V — real
                        multipliers, no CMVM structure)
  Add  (broadcast)   -> per output scalar: 1 AddSub
  Sub  (broadcast)   -> per output scalar: 1 AddSub(sign=-1)
  Mul  (broadcast)   -> per output scalar: 1 Mul
  ReLU               -> per output scalar: 1 ReLU
  UnaryLUT           -> per output scalar: 1 Lookup(table)
  SumReduce(axis)    -> per output scalar: (K-1) AddSubs where K = in_shape[axis]
  MaxReduce(axis)    -> per output scalar: (K-1) pairwise maxes, each expanded
                        as max(a,b) = ReLU(a-b) + b — 2 AddSubs + 1 ReLU, exact
                        in fixed point and built purely from DAIS ops (no Mux
                        vertex needed)
  Output             -> not vertices; becomes graph-level output projections
                        (vertex_id, shift, neg) mirroring DAIS's out_idxs/...

Reductions honour ``keepdims``: the reduced axis is either removed from the
output shape or kept with extent 1 (softmax needs the latter for downstream
right-aligned broadcasting).

Binary ops mark their incoming edges with port=0 / port=1 so AddSub
non-commutativity (sub) is expressible in the IR.
"""
import math

from heterograph import HGraph
from ir.framework import Lowering
from ir.op import OP_IR, ported_inputs
from ir.arch import ARCH_IR


# ---------- shape helpers ---------------------------------------------------

def _prod(s):
    """Product of the dims in shape ``s`` (element count; 1 for scalar)."""
    n = 1
    for d in s: n *= d
    return n


def _flatten(coords, shape) -> int:
    """Row-major (C-order) flat index."""
    n = 0
    for c, d in zip(coords, shape):
        n = n * d + c
    return n


def _unflatten(flat: int, shape) -> tuple:
    """Inverse of ``_flatten``: row-major flat index back to coordinate tuple."""
    coords = []
    for d in reversed(shape):
        coords.append(flat % d)
        flat //= d
    return tuple(reversed(coords))


def _broadcast_flat(out_coords, in_shape, out_shape) -> int:
    """Flat index into `in_shape` corresponding to `out_coords` in `out_shape`,
    applying numpy-style broadcasting (right-aligned; size-1 dims collapse)."""
    if not in_shape:
        return 0
    offset = len(out_shape) - len(in_shape)
    in_coords = [out_coords[i + offset] for i in range(len(in_shape))]
    in_coords = [c if d > 1 else 0 for c, d in zip(in_coords, in_shape)]
    return _flatten(in_coords, in_shape)


# ---------- scalar-emission helpers -----------------------------------------

def _arch_set(h: HGraph, v: int, src: int, **fields):
    """Emit Arch-IR pmap slice with provenance pointer to src (Op-IR vertex)."""
    fields["_type"] = fields.pop("op_type")
    h.pmap[v] = {**fields, "provenance": src}


def _set_port(h: HGraph, s: int, t: int, port: int):
    """Tag the edge s->t with its operand ``port`` (0|1) under 'arch'."""
    h.pmap[(s, t)] = {"port": port}


def _emit_addsub(h: HGraph, a: int, b: int, qint: dict, src: int,
                 sign: int = 1, shift: int = 0) -> int:
    """Emit an AddSub vertex ``a + sign*b*2^shift`` with ports wired 0/1."""
    v = h.add_vx()
    _arch_set(h, v, src, op_type="AddSub", sign=sign, shift=shift, qint=qint)
    h.add_edge(a, v); _set_port(h, a, v, 0)
    h.add_edge(b, v); _set_port(h, b, v, 1)
    return v


def _emit_mul(h: HGraph, a: int, b: int, qint: dict, src: int) -> int:
    """Emit a Mul vertex ``a * b`` with ports wired 0/1."""
    v = h.add_vx()
    _arch_set(h, v, src, op_type="Mul", qint=qint)
    h.add_edge(a, v); _set_port(h, a, v, 0)
    h.add_edge(b, v); _set_port(h, b, v, 1)
    return v


def _q_value(x: float, max_frac: int = 16) -> dict:
    """Minimal qint exactly representing the value x — used for weight/bias
    Consts. Alkaid's C++ interpreter (and realistic hardware) assume constant
    operands carry their actual precision, not a blanket-wide tensor grid:
    blanket f12 consts made C++ MULs mis-compute (1.0 x 3.5 -> 0.0)."""
    if x == 0.0:
        return {"signed": False, "int_bits": 1, "frac_bits": 0}
    f = 0
    while f < max_frac and (x * (1 << f)) != int(x * (1 << f)):
        f += 1
    mag = abs(x)
    i = max(0, math.ceil(math.log2(mag + 2.0 ** (-f - 8))))
    # ensure representability: |x| <= 2^i - 2^-f for positives
    while x > 0 and x > 2.0 ** i - 2.0 ** (-f):
        i += 1
    return {"signed": x < 0, "int_bits": i, "frac_bits": f}


def _q_prod(aq: dict, bq: dict) -> dict:
    """Exact product qint (no rounding)."""
    return {"signed": aq["signed"] or bq["signed"],
            "int_bits": aq["int_bits"] + bq["int_bits"] + 1,
            "frac_bits": aq["frac_bits"] + bq["frac_bits"]}


def _q_sum2(aq: dict, bq: dict, sign: int = 1, shift: int = 0) -> dict:
    """Exact qint of a two-operand add/sub (operand 1 shifted by 2^shift).

    ALIR's C++ interpreter (and Alkaid's own traced programs) assume
    arithmetic ops carry EXACT result intervals — narrowing only happens at
    explicit quantize ops. Violating that contract (tensor-level qints on
    scalar ops) made the C++ path mis-compute and crash.
    """
    return {"signed": aq["signed"] or bq["signed"] or sign < 0,
            "int_bits": max(aq["int_bits"], bq["int_bits"] + shift) + 1,
            "frac_bits": max(aq["frac_bits"], bq["frac_bits"] - shift)}


def _q_acc(q: dict, n_terms: int) -> dict:
    """Exact accumulator qint for summing n_terms values of qint q."""
    return {**q, "signed": True,
            "int_bits": q["int_bits"] + max(1, math.ceil(math.log2(max(n_terms, 2))))}


def _emit_quantize(h: HGraph, a: int, qint: dict, src: int) -> int:
    """Emit a (non-negating) Quantize vertex requantising ``a`` to ``qint``."""
    v = h.add_vx()
    _arch_set(h, v, src, op_type="Quantize", negate=False, qint=qint)
    h.add_edge(a, v)
    return v


def _emit_round_half(h: HGraph, a: int, a_qint: dict, target_f: int,
                     src: int) -> int:
    """Emit ``a + 2^-(target_f + 1)`` so a downstream ALIR truncation to
    ``target_f`` fractional bits becomes round-half-up — the semantics of
    HGQ's RND quantizers (round(x) = trunc(x + LSB/2)). Alkaid's own frontend
    applies the same trick; without it every narrowing point carries a
    systematic -LSB/2 truncation bias that 64-wide accumulations amplify.

    Realised as Const(half) + AddSub, NOT AddConst: AddConst packs its
    constant into a 32-bit data_low, which overflows for coarse targets
    (target_f can be as low as -21 on learned per-element grids)."""
    half = 2.0 ** (-(target_f + 1))
    c = h.add_vx()
    _arch_set(h, c, src, op_type="Const", value=half,
              qint={"signed": False, "int_bits": max(1, -target_f),
                    "frac_bits": max(0, target_f + 1)})
    q = {"signed": True,
         "int_bits": max(a_qint["int_bits"], max(1, -target_f)) + 1,
         "frac_bits": max(a_qint["frac_bits"], target_f + 1)}
    v = h.add_vx()
    _arch_set(h, v, src, op_type="AddSub", sign=1, shift=0, qint=q)
    h.add_edge(a, v); _set_port(h, a, v, 0)
    h.add_edge(c, v); _set_port(h, c, v, 1)
    return v


def _narrows(from_q: dict, to_q: dict) -> bool:
    """True if truncating from from_q to to_q drops fractional bits."""
    return to_q["frac_bits"] < from_q["frac_bits"]


# ---------- exact value-interval tracking (mirrors Alkaid's propagation) -----
# Envelope qints ((s,i,f) with +1 int bit per add) blow up 2^K on K-term
# chains; Alkaid tracks TRUE (min, max, step) per op. The lowering does the
# same: every scalar gets a tight interval in ``qiv`` (consumed verbatim by
# the emit bridge), plus a minimal (s,i,f) envelope in ``qint`` for Arch-IR
# validation and the RTL width path.

def _iv_of_qint(q: dict) -> tuple:
    """The (lo, hi, step) interval spanning a qint's full declared grid."""
    step = 2.0 ** (-q["frac_bits"])
    hi = 2.0 ** q["int_bits"] - step
    lo = -(2.0 ** q["int_bits"]) if q["signed"] else 0.0
    return (lo, hi, step)


def _env_of_iv(iv: tuple) -> dict:
    """Minimal (signed, int_bits, frac_bits) envelope covering interval ``iv``."""
    lo, hi, st = iv
    f = -int(round(math.log2(st)))
    signed = lo < 0
    span = max(abs(lo), hi + st, st)
    i = max(0, math.ceil(round(math.log2(span), 9)))
    return {"signed": signed, "int_bits": i, "frac_bits": f}


def _iv_add(a: tuple, b: tuple, sign: int = 1, shift: int = 0) -> tuple:
    """Exact interval of ``a + sign*b*2^shift`` (min/max/step arithmetic)."""
    s = 2.0 ** shift
    b0, b1 = b[0] * s, b[1] * s
    if sign < 0:
        b0, b1 = -b1, -b0
    return (a[0] + b0, a[1] + b1, min(a[2], b[2] * s))


def _iv_mul(a: tuple, b: tuple) -> tuple:
    """Exact interval of ``a * b`` (corner products; steps multiply)."""
    c = [a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1]]
    return (min(c), max(c), a[2] * b[2])


def _iv_relu(a: tuple) -> tuple:
    """Exact interval of ``ReLU(a)`` — clamp lo/hi at zero, keep step."""
    return (max(0.0, a[0]), max(0.0, a[1]), a[2])


def _iv_quant(a: tuple, declared: dict) -> tuple:
    """Interval after quantizing a to the declared grid (trunc + wrap)."""
    lo, hi, st = _iv_of_qint(declared)
    if a[0] >= lo and a[1] <= hi:
        return (math.floor(round(a[0] / st, 9)) * st,
                math.floor(round(a[1] / st, 9)) * st, st)
    return (lo, hi, st)


def _cap_quantize_q(qa: dict, dq: dict) -> dict:
    """The qint a Quantize from qa toward declared dq may legally carry.

    Alkaid's codegen forbids WIDENING quantizes over unsigned values (its
    tracer never emits any widening quantize), so cap each dimension at the
    input's: a wider declared frac/int is an identity in that dimension.
    The result is exactly the value's representation after quantization —
    always contained in the declared type."""
    f_e = min(dq["frac_bits"], qa["frac_bits"])
    wa = int(qa["signed"]) + qa["int_bits"]
    wd = int(dq["signed"]) + dq["int_bits"]
    if wd < wa:   # genuine int/sign narrowing (wrap)
        s_e, i_e = dq["signed"], dq["int_bits"]
    else:         # identity direction: keep the input's range
        s_e, i_e = qa["signed"], qa["int_bits"]
    return {"signed": s_e, "int_bits": i_e, "frac_bits": f_e}


def _chain_sum(h: HGraph, terms: list, qint: dict, src: int,
               acc_qint: dict | None = None) -> int:
    """Left-fold chain of AddSubs over `terms`; returns the final accumulator.

    Single-rounding semantics (matches HGQ/ALIR: accumulate wide, quantize
    once): intermediate partial sums carry ``acc_qint`` (exact width) and only
    the FINAL op carries the declared ``qint``, with a +half-LSB pre-add so
    the final truncation is round-half-up (RND). Without acc_qint every
    partial sum would round — 64-term chains then diverge from the trained
    function.
    """
    if len(terms) == 1:
        # no adds to attach the rounding to — explicit quantize if needed
        if acc_qint is None:
            return terms[0]
        t = terms[0]
        if _narrows(acc_qint, qint):
            t = _emit_round_half(h, t, acc_qint, qint["frac_bits"], src)
        return _emit_quantize(h, t, qint, src)
    acc = terms[0]
    for t in terms[1:-1]:
        acc = _emit_addsub(h, acc, t, acc_qint or qint, src)
    if acc_qint is not None and _narrows(acc_qint, qint):
        acc = _emit_round_half(h, acc, acc_qint, qint["frac_bits"], src)
    return _emit_addsub(h, acc, terms[-1], qint, src)


def _emit_mul_gen(h: HGraph, a: int, b: int, qint: dict, src: int) -> int:
    """Alias of _emit_mul for elementwise / act-x-act use (same Arch vertex)."""
    return _emit_mul(h, a, b, qint, src)


def _emit_lookup(h: HGraph, a: int, table: str, qint: dict, src: int,
                 round_mode: str = "RND_CONV", overflow_mode: str = "SAT",
                 fn_params: dict | None = None,
                 grid_qint: dict | None = None) -> int:
    """Emit a unary Lookup vertex applying named ``table`` to ``a``."""
    v = h.add_vx()
    _arch_set(h, v, src, op_type="Lookup", table=table, qint=qint,
              round_mode=round_mode, overflow_mode=overflow_mode,
              fn_params=fn_params, grid_qint=grid_qint)
    h.add_edge(a, v)
    return v


def _reduce_in_coords(out_coords: tuple, ax: int, k: int, keepdims: bool) -> tuple:
    """Input coords for a reduction output coordinate at reduction step k.
    keepdims=True: output kept the axis (extent 1) — substitute k there.
    keepdims=False: axis was removed — re-insert k."""
    oc = list(out_coords)
    if keepdims:
        oc[ax] = k
        return tuple(oc)
    return tuple(oc[:ax] + [k] + oc[ax:])


# ---------- main lowering ---------------------------------------------------

def _topo_order(g: HGraph) -> list[int]:
    """Topological order of ``g`` (predecessors before successors)."""
    visited = set()
    order: list[int] = []
    def dfs(v):
        """Post-order DFS; ``order`` ends up reverse-topological."""
        visited.add(v)
        for u in g.out_vx(v):
            if u not in visited: dfs(u)
        order.append(v)
    for v in g.vertices:
        if v not in visited: dfs(v)
    order.reverse()
    return order


def _identify_matmul_inputs(g_op: HGraph, mm: int):
    """Return (weight_vertex, activation_vertex) for a MatMul. Falls back on
    'whichever input is a Const(role=weight)' first; otherwise picks the 2-D
    Const if any."""
    ins = list(g_op.in_vx(mm))
    if len(ins) != 2:
        raise RuntimeError(f"MatMul {mm} has {len(ins)} inputs, expected 2")
    roles = []
    for u in ins:
        p = g_op.pmap[u]
        roles.append(p.get("role") if p.get("_type") == "Const" else None)
    if "weight" in roles:
        widx = roles.index("weight")
        return ins[widx], ins[1 - widx]
    # fallback
    shapes = [g_op.pmap[u]["shape"] for u in ins]
    widx = 0 if len(shapes[0]) == 2 else 1
    return ins[widx], ins[1 - widx]


def _lower(g_op: HGraph) -> HGraph:
    """Scalar expansion under the ALIR arithmetic contract: every arithmetic
    op carries its EXACT result interval (tracked per scalar in ``q_of``);
    narrowing to a tensor op's declared qint happens ONLY through explicit
    round-half + Quantize ops. Alkaid's C++ interpreter and backends assume
    this contract (its own tracer produces exactly that shape); tensor-level
    qints stamped on scalar ops made them mis-compute."""
    h = HGraph()
    scalars: dict[int, list[int]] = {}
    q_of: dict[int, tuple] = {}      # per-scalar EXACT (min, max, step)
    inp_shifts: list[int] = []
    outputs: list[dict] = []
    cmvm_regions: list[dict] = []    # const-weight MatMul rows for DA splice

    def _stamp_iv(s: int, iv: tuple) -> int:
        """Record scalar ``s``'s exact interval and its envelope qint/qiv slice."""
        q_of[s] = iv
        h.pmap[s]["qint"] = _env_of_iv(iv)
        h.pmap[s]["qiv"] = list(iv)
        return s

    def mul_x(a: int, b: int, src: int) -> int:
        """Emit ``a * b`` with its exact interval tracked."""
        iv = _iv_mul(q_of[a], q_of[b])
        return _stamp_iv(_emit_mul(h, a, b, _env_of_iv(iv), src), iv)

    def add_x(a: int, b: int, src: int, sign: int = 1, shift: int = 0) -> int:
        """Emit ``a + sign*b*2^shift`` with its exact interval tracked."""
        iv = _iv_add(q_of[a], q_of[b], sign, shift)
        return _stamp_iv(
            _emit_addsub(h, a, b, _env_of_iv(iv), src, sign=sign, shift=shift), iv)

    def chain_x(terms: list, src: int) -> int:
        """Left-fold ``terms`` into one accumulator via exact-interval adds."""
        acc = terms[0]
        for t in terms[1:]:
            acc = add_x(acc, t, src)
        return acc

    def max_x(a: int, b: int, src: int) -> int:
        """max(a, b) = ReLU(a - b) + b — exact in fixed point, with EXACT
        intervals throughout (the ALIR arithmetic contract; the earlier
        helper stamped the declared envelope on the intermediates, which
        mis-generates RTL — the contract-#6 class)."""
        d = add_x(a, b, src, sign=-1)
        s = d
        if q_of[d][0] < 0:
            iv = _iv_relu(q_of[d])
            rv = h.add_vx()
            _arch_set(h, rv, src, op_type="ReLU", negate=False,
                      qint=_env_of_iv(iv))
            h.add_edge(d, rv)
            _stamp_iv(rv, iv)
            s = rv
        # else: a - b provably non-negative -> max(a, b) == a; the add below
        # still reconstructs it exactly ((a-b) + b) with exact intervals.
        return add_x(s, b, src)

    def const_x(val: float, src: int, qint: dict | None = None) -> int:
        """Emit a Const scalar for ``val`` (with the zero-const interval workaround)."""
        cq = _q_value(val)
        # A value-0 const gets interval (0,3,1), not (0,0,1): a single-value
        # interval has zero minimal width — Alkaid's Verilog codegen emits
        # zero-width wires for it, and even 1-bit zeros trip out-of-range
        # bit selects in shift_adder instantiations (SELRANGE -> wrong RTL).
        iv = (0.0, 3.0, 1.0) if val == 0.0 \
            else (val, val, 2.0 ** (-cq["frac_bits"]))
        c = h.add_vx()
        _arch_set(h, c, src, op_type="Const", value=val, qint=cq)
        return _stamp_iv(c, iv)

    def round_half_x(a: int, target_f: int, src: int) -> int:
        """Add a half-LSB at ``target_f`` so a later truncation rounds half-up (RND)."""
        half = const_x(2.0 ** (-(target_f + 1)), src)
        return add_x(a, half, src)

    def narrow_x(a: int, declared: dict, src: int) -> int:
        """Round (RND) + Quantize ``a`` toward ``declared`` where it narrows.
        Where the value is already on the declared grid and in range, the
        quantize is an identity and nothing is emitted — matching Alkaid's
        contract that quantizes never widen."""
        iva = q_of[a]
        lo, hi, st = _iv_of_qint(declared)
        on_grid = iva[2] >= st
        in_range = iva[0] >= lo and iva[1] <= hi
        if on_grid and in_range:
            return a
        s = a
        if iva[2] < st:   # narrowing grid: RND half-LSB first
            target_f = -int(round(math.log2(st)))
            s = round_half_x(a, target_f, src)
        iv2 = _iv_quant(q_of[s], declared)
        s2 = _emit_quantize(h, s, _env_of_iv(iv2), src)
        return _stamp_iv(s2, iv2)

    def zero_x(src: int) -> int:
        """Emit a literal Const 0 scalar (used for pruned elements)."""
        return const_x(0.0, src)

    for v in _topo_order(g_op):
        p = g_op.pmap[v]
        op = p["_type"]
        qint = p["qint"]

        if op == "Const":
            shape = p["shape"]; role = p["role"]
            n = _prod(shape)
            sc: list[int] = []
            if role == "input":
                elem_iv = p.get("elem_iv")
                for _e in range(n):
                    nv = h.add_vx()
                    _arch_set(h, nv, v, op_type="Input",
                              buf_idx=len(inp_shifts), qint=qint)
                    inp_shifts.append(0)
                    # exact per-element interval when the caller knows it (a
                    # carved cut edge) — the tracker continues the producer's
                    # intervals; otherwise the declared-qint envelope
                    iv = tuple(elem_iv[_e]) if elem_iv is not None \
                        else _iv_of_qint(qint)
                    _stamp_iv(nv, iv)
                    h.pmap[nv]["qint"] = qint   # keep declared
                    sc.append(nv)
            else:  # weight or bias; real values when the Op-IR Const has them
                vals = p.get("values")
                if vals is not None and len(vals) != n:
                    raise RuntimeError(
                        f"Const {v}: values length {len(vals)} != prod(shape) {n}")
                for i in range(n):
                    if vals is not None:
                        sc.append(const_x(float(vals[i]), v))
                    else:
                        nv = h.add_vx()
                        _arch_set(h, nv, v, op_type="Const", value=0.0, qint=qint)
                        _stamp_iv(nv, _iv_of_qint(qint))
                        h.pmap[nv]["qint"] = qint
                        sc.append(nv)
            scalars[v] = sc

        elif op == "MatMul":
            wvx, avx = _identify_matmul_inputs(g_op, v)
            wshape = g_op.pmap[wvx]["shape"]   # [K, N]
            ashape = g_op.pmap[avx]["shape"]   # [..., K]
            K, N = wshape
            out_shape = p["shape"]
            wvals = g_op.pmap[wvx].get("values")
            n_rows = _prod(out_shape) // N
            # CMVM region metadata: with real weights, each batch row is a
            # constant-matrix-vector multiply the emit bridge can hand to
            # Alkaid's DA solver (cmvm_solve), replacing the naive
            # multiplier ops recorded in op_ids with shift-add fragments.
            region = None
            if wvals is not None:
                region = {"kernel": [[float(wvals[k * N + n]) for n in range(N)]
                                     for k in range(K)],
                          "rows": [], "op_ids": []}
                cmvm_regions.append(region)
            sc_all: dict[int, int] = {}
            for row in range(n_rows):
                batch = _unflatten(row, out_shape[:-1]) if len(out_shape) > 1 else ()
                row_inputs = [scalars[avx][_flatten(tuple(batch) + (k,), ashape)]
                              for k in range(K)]
                start = len(h.vertices)
                row_pre: list[int] = []
                for n_o in range(N):
                    terms = [mul_x(row_inputs[k], scalars[wvx][k * N + n_o], v)
                             for k in range(K)]
                    row_pre.append(chain_x(terms, v))
                if region is not None:
                    # ids created just now are exactly this row's naive
                    # muls + chain addsubs — the fragment replaces them
                    region["rows"].append({
                        "inputs": row_inputs,
                        "outputs": list(row_pre),
                        "in_qivs": [list(q_of[s]) for s in row_inputs],
                        "out_qivs": [list(q_of[s]) for s in row_pre],
                        "op_ids": list(range(start, len(h.vertices))),
                    })
                for n_o in range(N):
                    sc_all[row * N + n_o] = narrow_x(row_pre[n_o], qint, v)
            scalars[v] = [sc_all[i] for i in range(_prod(out_shape))]

        elif op == "ActMatMul":
            avx, bvx = ported_inputs(g_op, v)
            ashape = g_op.pmap[avx]["shape"]   # [..., M, K]
            bshape = g_op.pmap[bvx]["shape"]
            transpose_b = p.get("transpose_b", False)
            K = ashape[-1]
            out_shape = p["shape"]
            sc: list[int] = []
            for out_flat in range(_prod(out_shape)):
                out_coords = _unflatten(out_flat, out_shape)
                m = out_coords[-2] if len(out_shape) >= 2 else 0
                n_o = out_coords[-1]
                batch = out_coords[:-2]
                terms = []
                for k in range(K):
                    a_flat = _flatten(tuple(batch) + (m, k), ashape)
                    b_coords = (n_o, k) if transpose_b else (k, n_o)
                    b_flat = _flatten(tuple(batch) + b_coords, bshape)
                    terms.append(mul_x(scalars[avx][a_flat],
                                       scalars[bvx][b_flat], v))
                sc.append(narrow_x(chain_x(terms, v), qint, v))
            scalars[v] = sc

        elif op in ("Add", "Sub", "Mul"):
            if op == "Sub":
                ins = list(ported_inputs(g_op, v))
            else:
                ins = list(g_op.in_vx(v))
            sh = [g_op.pmap[u]["shape"] for u in ins]
            out_shape = p["shape"]
            sc: list[int] = []
            for out_flat in range(_prod(out_shape)):
                out_coords = _unflatten(out_flat, out_shape)
                a_s = scalars[ins[0]][_broadcast_flat(out_coords, sh[0], out_shape)]
                b_s = scalars[ins[1]][_broadcast_flat(out_coords, sh[1], out_shape)]
                if op == "Mul":
                    r = mul_x(a_s, b_s, v)
                else:
                    r = add_x(a_s, b_s, v, sign=-1 if op == "Sub" else 1)
                sc.append(narrow_x(r, qint, v))
            scalars[v] = sc

        elif op == "ReLU":
            ins = list(g_op.in_vx(v))
            sc: list[int] = []
            for i in range(_prod(p["shape"])):
                s = scalars[ins[0]][i]
                if q_of[s][0] < 0:
                    iv = _iv_relu(q_of[s])
                    rv = h.add_vx()
                    _arch_set(h, rv, v, op_type="ReLU", negate=False,
                              qint=_env_of_iv(iv))
                    h.add_edge(s, rv)
                    _stamp_iv(rv, iv)
                    s = rv
                # else: provably non-negative — ReLU is an identity, and
                # Alkaid's codegen asserts against emitting it (contract:
                # its tracer folds such ReLUs; ours must too)
                sc.append(narrow_x(s, qint, v))
            scalars[v] = sc

        elif op == "UnaryLUT":
            ins = list(g_op.in_vx(v))
            table = p["table"]
            rnd = p.get("round_mode", "RND_CONV")
            ovf = p.get("overflow_mode", "SAT")
            prm = p.get("fn_params")
            box = _iv_of_qint(qint)
            from emit.tables import content_interval
            sc: list[int] = []
            for i in range(_prod(p["shape"])):
                a = scalars[ins[0]][i]
                # The Lookup's interval is the TABLE CONTENT envelope over
                # the producer scalar's exact domain — not the declared oq
                # box. Alkaid infers the ROM word width from the values while
                # the port reads the op's declared width; a wider declaration
                # drops the sign bit of every negative entry in the baseline
                # emit (tanh in [-1,1] declared s2f5: -27 read as +101). The
                # tight stamp makes declared == inferred by construction and
                # gives downstream ops the true bound (a softmax denominator
                # tracks L*max(exp), not L*boxmax — 4x smaller inv ROM).
                civ = content_interval(table, q_of[a], box, rnd, ovf, prm)
                s = _emit_lookup(h, scalars[ins[0]][i], table,
                                 _env_of_iv(civ), v, rnd, ovf, prm,
                                 grid_qint=qint)
                _stamp_iv(s, civ)
                sc.append(s)
            scalars[v] = sc

        elif op == "Quantize":
            # Explicit requantisation, optionally PER ELEMENT (elem_kif) —
            # where an HGQ model's learned input quantizers land. PRUNED
            # elements (total width <= 0) become literal Const 0.
            ins = list(g_op.in_vx(v))
            elem = p.get("elem_kif")
            sc: list[int] = []
            for i in range(_prod(p["shape"])):
                if elem is not None:
                    k_, i_, f_ = elem[i]
                    if k_ + i_ + f_ <= 0:   # pruned element
                        sc.append(zero_x(v))
                        continue
                    eq = {"signed": bool(k_), "int_bits": int(i_),
                          "frac_bits": int(f_)}
                else:
                    eq = qint
                sc.append(narrow_x(scalars[ins[0]][i], eq, v))
            scalars[v] = sc

        elif op == "Gather":
            # Pure re-indexing view (im2col / pool windows / flatten): emits
            # ZERO arch vertices — output scalar e aliases the producer's
            # scalar index_map[e] (repeats allowed: overlapping windows).
            # index -1 is a 'same'-padding tap: a literal zero const.
            # No narrowing here by design: Gather is wiring, its declared
            # qint is the producer's, and every rounding point downstream is
            # an explicit Quantize/narrow. Gather is in _NO_DESCENDANT_OK for
            # the op->arch provenance gate for exactly this reason.
            ins = list(g_op.in_vx(v))
            src_sc = scalars[ins[0]]
            pad = None
            sc = []
            for i in p["index_map"]:
                if i >= 0:
                    sc.append(src_sc[i])
                    continue
                if pad is None:       # one shared zero const for all pad taps
                    pad = zero_x(v)
                sc.append(pad)
            scalars[v] = sc

        elif op in ("SumReduce", "MaxReduce"):
            ins = list(g_op.in_vx(v))
            in_shape = g_op.pmap[ins[0]]["shape"]
            out_shape = p["shape"]
            ax = p["axis"]
            keepdims = p.get("keepdims", False)
            K = in_shape[ax]
            s_pow2 = p.get("scale_pow2", 0)
            zero = zero_x(v) if (op == "SumReduce" and s_pow2) else None
            sc: list[int] = []
            for out_flat in range(_prod(out_shape)):
                out_coords = _unflatten(out_flat, out_shape)
                terms = []
                for k in range(K):
                    in_coords = _reduce_in_coords(out_coords, ax, k, keepdims)
                    terms.append(scalars[ins[0]][_flatten(in_coords, in_shape)])
                if op == "SumReduce":
                    full = chain_x(terms, v)
                    if s_pow2:
                        # HGQ QSum's post-sum power-of-two scale:
                        # 0 + acc * 2^s (exact), then narrow if declared asks
                        full = add_x(zero, full, v, shift=s_pow2)
                    sc.append(narrow_x(full, qint, v))
                else:
                    full = terms[0]
                    for t in terms[1:]:
                        full = max_x(full, t, v)
                    sc.append(narrow_x(full, qint, v))
            scalars[v] = sc

        elif op == "Output":
            ins = list(g_op.in_vx(v))
            for i in range(_prod(p["shape"])):
                s = narrow_x(scalars[ins[0]][i], qint, v)
                outputs.append({"vertex_id": s, "shift": 0, "neg": False})
            # no scalars to record for Output

        else:
            raise RuntimeError(f"unsupported Op-IR op_type {op!r}")

    h.pmap["arch"] = {
        "spec_version": 0,
        "inp_shifts": inp_shifts,
        "outputs": outputs,
        "cmvm_regions": cmvm_regions,
    }
    return h


from preservation.structural import make_preservations

LOWER_OP_TO_ARCH = Lowering(
    name="Op -> Arch (scalar-expand)",
    src=OP_IR, dst=ARCH_IR, fn=_lower,
    preservations=make_preservations(src_ns="op", dst_ns="arch"),
)
