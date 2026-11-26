"""
Cross-IR preservation invariants.

Each is a callable (src_g, dst_g) -> list[Issue] that runs after a Lowering's
fn produces dst_g. Wired into Lowering.preservations so the framework auto-
checks them post-lowering.

Implemented for v1:
  - preserve_input_count       — scalar-element input count matches across IRs
  - preserve_output_count      — scalar-element output count matches across IRs
  - preserve_qint_at_outputs   — output qint preserved (NN/Op/Arch only;
                                 RTL uses width and is checked by port_width_match)
  - preserve_provenance        — every dst vertex has provenance pointing to a
                                 valid src vertex; every COMPUTE source vertex
                                 (Output markers excepted) has a descendant.
"""
from __future__ import annotations
from heterograph import HGraph
from ir.framework import Issue, Severity, Preservation


# ---------- helpers per-IR --------------------------------------------------
# IRs disagree about how to count "inputs" and "outputs" (vertex vs scalar
# vs graph-level projection). These helpers normalise to scalar element counts.

def _prod(s):
    """Product of a shape's dimensions (empty shape -> 1, a scalar)."""
    n = 1
    for d in s: n *= d
    return n


def _nn_infer_shape(g: HGraph, v: int) -> list[int]:
    """Recursive shape inference at NN-IR. Mirrors what lower_nn_to_op does
    internally, but stays local so we don't import the lowering."""
    from ir.nn import broadcast_shapes, conv2d_out_hw
    p = g.pmap[v]
    op = p.get("_type")
    if op == "Input":
        return list(p.get("shape", []))
    ins = list(g.in_vx(v))
    if op == "Add":
        return broadcast_shapes([_nn_infer_shape(g, u) for u in ins])
    in_shape = _nn_infer_shape(g, ins[0]) if ins else []
    if op in ("Dense", "Embedding"):
        return in_shape[:-1] + [p["out_features"]]
    if op == "SumPool":
        ax = p.get("axis", 0)
        return [d for i, d in enumerate(in_shape) if i != ax]
    if op == "Conv2D":
        return conv2d_out_hw(in_shape, p["kernel_size"],
                             p.get("strides", [1, 1]),
                             p.get("padding", "valid")) + [p["out_channels"]]
    if op in ("MaxPool2D", "AvgPool2D"):
        return conv2d_out_hw(in_shape, p["pool_size"], p["strides"]) \
            + [in_shape[2]]
    if op == "Flatten":
        return [_prod(in_shape)]
    return in_shape   # ReLU, LeakyReLU, ActLUT, Softmax, BatchNorm, Output


def _input_elements(g: HGraph, ns: str) -> int:
    """Scalar-element input count for `g` under IR namespace `ns`."""
    if ns == "nn":
        return sum(_prod(g.pmap[v].get("shape", []))
                   for v in g.vertices
                   if g.pmap[v].get("_type") == "Input")
    if ns == "op":
        return sum(_prod(g.pmap[v].get("shape", []))
                   for v in g.vertices
                   if g.pmap[v].get("_type") == "Const"
                   and g.pmap[v].get("role") == "input")
    if ns == "arch":
        return sum(1 for v in g.vertices
                   if g.pmap[v].get("_type") == "Input")
    if ns == "rtl":
        return sum(1 for v in g.vertices
                   if g.pmap[v].get("_type") == "Port"
                   and g.pmap[v].get("direction") == "in")
    return 0


def _output_elements(g: HGraph, ns: str) -> int:
    """Scalar-element output count for `g` under IR namespace `ns`."""
    if ns == "nn":
        outs = [v for v in g.vertices if g.pmap[v].get("_type") == "Output"]
        return sum(_prod(_nn_infer_shape(g, v)) for v in outs)
    if ns == "op":
        outs = [v for v in g.vertices if g.pmap[v].get("_type") == "Output"]
        return sum(_prod(g.pmap[v].get("shape", [])) for v in outs)
    if ns == "arch":
        return len(g.pmap.get(ns, {}).get("outputs", []))
    if ns == "rtl":
        return sum(1 for v in g.vertices
                   if g.pmap[v].get("_type") == "Port"
                   and g.pmap[v].get("direction") == "out")
    return 0


def _output_qints(g: HGraph, ns: str) -> list:
    """Per-scalar-output qint, in declaration order. Tensor-level IRs replicate
    the Output's qint per element so the count matches scalar IRs downstream."""
    if ns in ("nn", "op"):
        out = []
        for v in g.vertices:
            slc = g.pmap[v]
            if slc.get("_type") != "Output":
                continue
            shape = _nn_infer_shape(g, v) if ns == "nn" else slc.get("shape", [])
            qint = slc.get("qint")
            for _ in range(_prod(shape)):
                out.append(qint)
        return out
    if ns == "arch":
        prog = g.pmap.get(ns, {})
        return [g.pmap[proj["vertex_id"]].get("qint")
                for proj in prog.get("outputs", [])]
    return []


# Op-types in each IR that don't need a downstream descendant. Output markers
# in NN/Op IRs become graph-level projections in Arch-IR, not vertices.
# Gather is pure re-indexing: its Op->Arch lowering emits zero vertices
# (scalar aliasing), so no arch vertex ever carries its provenance.
_NO_DESCENDANT_OK = {
    "nn": {"Output"},
    "op": {"Output", "Gather"},
    "arch": set(),
    "rtl": set(),
}


# ---------- the four invariants ---------------------------------------------

def preserve_input_count(src_g, dst_g, src_ns: str, dst_ns: str) -> list[Issue]:
    """Invariant: scalar input-element count is unchanged across the lowering."""
    a = _input_elements(src_g, src_ns)
    b = _input_elements(dst_g, dst_ns)
    if a != b:
        return [Issue(Severity.ERROR, "preservation",
                      f"input element count not preserved: src={a}, dst={b}")]
    return []


def preserve_output_count(src_g, dst_g, src_ns: str, dst_ns: str) -> list[Issue]:
    """Invariant: scalar output-element count is unchanged across the lowering."""
    a = _output_elements(src_g, src_ns)
    b = _output_elements(dst_g, dst_ns)
    if a != b:
        return [Issue(Severity.ERROR, "preservation",
                      f"output element count not preserved: src={a}, dst={b}")]
    return []


def preserve_qint_at_outputs(src_g, dst_g, src_ns: str, dst_ns: str) -> list[Issue]:
    """Invariant: each output's qint is preserved, or the dst carries a tighter (containable) type."""
    if dst_ns == "rtl":
        return []   # RTL uses width; checked elsewhere
    qs = _output_qints(src_g, src_ns)
    qd = _output_qints(dst_g, dst_ns)
    if len(qs) != len(qd):
        return [Issue(Severity.ERROR, "preservation",
                      f"output count differs (qint check skipped): src={len(qs)} dst={len(qd)}")]
    issues = []
    for i, (a, b) in enumerate(zip(qs, qd)):
        if a == b:
            continue
        # Semantic containment: the dst may carry a TIGHTER representation
        # than declared (the Op->Arch lowering tracks exact per-scalar
        # intervals and never widens a quantize — an Alkaid backend
        # contract). Sound iff every dst value is representable in the
        # declared src type: coarser-or-equal grid, no extra range, and no
        # negatives under an unsigned declaration.
        contained = (b["frac_bits"] <= a["frac_bits"]
                     and int(b["signed"]) + b["int_bits"]
                     <= int(a["signed"]) + a["int_bits"]
                     and (not b["signed"] or a["signed"]))
        if not contained:
            issues.append(Issue(Severity.ERROR, f"output {i}",
                                f"qint not preserved (nor contained): src={a}, dst={b}"))
    return issues


def preserve_provenance(src_g, dst_g, src_ns: str, dst_ns: str) -> list[Issue]:
    """Invariant: every dst vertex traces to a valid src vertex, and no non-terminal src vertex is silently dropped."""
    issues = []
    seen_sources = set()
    for v in dst_g.vertices:
        prov = dst_g.pmap[v].get("provenance")
        if prov is None:
            issues.append(Issue(Severity.ERROR, f"vertex {v}",
                                f"missing provenance in {dst_ns}.*"))
            continue
        if not src_g.check_vx(prov):
            issues.append(Issue(Severity.ERROR, f"vertex {v}",
                                f"provenance={prov} is not a valid src vertex"))
            continue
        seen_sources.add(prov)
    # also accept output projections as referencing src vertices (Op->Arch
    # encodes Output's children there, not as Arch vertices)
    if dst_ns == "arch":
        prog = dst_g.pmap.get(dst_ns, {})
        for proj in prog.get("outputs", []):
            v = proj["vertex_id"]
            prov = dst_g.pmap[v].get("provenance")
            if prov is not None and src_g.check_vx(prov):
                # also count the Op-IR Output marker that this projection lowers from
                # — find the src Output vertex whose shape covers this projection.
                pass
    no_desc_ok = _NO_DESCENDANT_OK.get(src_ns, set())
    for s in src_g.vertices:
        if s in seen_sources:
            continue
        op = src_g.pmap[s].get("_type")
        if op in no_desc_ok:
            continue
        issues.append(Issue(Severity.ERROR, f"src vertex {s}",
                            f"({op}) never referenced as provenance — silently dropped?"))
    return issues


# ---------- factory ---------------------------------------------------------

def make_preservations(src_ns: str, dst_ns: str) -> list[Preservation]:
    """Return the standard 4-invariant suite, with IR namespaces baked in."""
    def _inputs(s, d):
        """Bind src/dst namespaces into preserve_input_count."""
        return preserve_input_count(s, d, src_ns, dst_ns)
    def _outputs(s, d):
        """Bind src/dst namespaces into preserve_output_count."""
        return preserve_output_count(s, d, src_ns, dst_ns)
    def _qint(s, d):
        """Bind src/dst namespaces into preserve_qint_at_outputs."""
        return preserve_qint_at_outputs(s, d, src_ns, dst_ns)
    def _prov(s, d):
        """Bind src/dst namespaces into preserve_provenance."""
        return preserve_provenance(s, d, src_ns, dst_ns)
    return [_inputs, _outputs, _qint, _prov]
