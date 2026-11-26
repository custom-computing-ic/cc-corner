"""
Lowering: Arch-IR (DAIS-flavored) -> RTL-IR.

Per-vertex mapping. Width is derived from each Arch-IR vertex's `qint`
(total_bits = signed + int_bits + frac_bits). Latencies are configurable.

  Input        -> Port(direction=in,  width)
  Const        -> Reg(kind=const,     width)
  AddSub       -> Logic(kind=addsub,  width, latency=add_latency)
  AddConst     -> Logic(kind=addconst,width, latency=add_latency)
  Mul          -> Logic(kind=mul,     width, latency=mul_latency)
  ReLU         -> Logic(kind=relu,    width, latency=0)
  Quantize     -> Logic(kind=quantize,width, latency=0)
  Lookup       -> Logic(kind=lookup,  width, latency=0)   # combinational ROM

Plus: each entry in graph-level `outputs` becomes a `Port(direction=out)`
vertex driven by the corresponding RTL counterpart.

Note: width is taken from the producing vertex's qint. The width-match rule
in RTL-IR enforces source.width == sink.width on every wire — which holds
trivially when DAIS qint propagation is consistent (and would catch a buggy
qint annotation).
"""
from heterograph import HGraph
from ir.framework import Lowering
from ir.arch import ARCH_IR
from ir.rtl import RTL_IR


def _bits(qint: dict) -> int:
    """Total bit-width of a qint: signed + int_bits + frac_bits."""
    return int(bool(qint["signed"])) + int(qint["int_bits"]) + int(qint["frac_bits"])


def make_lowering(mul_latency: int = 3, add_latency: int = 1):
    """Build an Arch->RTL Lowering with the given per-op latencies baked in.

    Args:
        mul_latency: cycles assigned to each Mul -> Logic(mul).
        add_latency: cycles assigned to each AddSub/AddConst -> Logic(add*).
    Returns:
        A Lowering mapping Arch-IR 1:1 onto RTL-IR primitives.
    """
    def _set(h, v, src, **fields):
        """Emit RTL-IR pmap slice with provenance pointer to the Arch source vertex."""
        fields["_type"] = fields.pop("op_type")
        h.pmap[v] = {**fields, "provenance": src}

    def _lower(g: HGraph) -> HGraph:
        """Map each Arch-IR vertex to its RTL primitive; realise outputs as Port(out)."""
        h = HGraph()
        new_id: dict[int, int] = {}

        for v in g.vertices:
            p = g.pmap[v]
            op = p["_type"]
            w = _bits(p["qint"])
            n = h.add_vx()
            new_id[v] = n
            if op == "Input":
                _set(h, n, v, op_type="Port", direction="in", width=w)
            elif op == "Const":
                _set(h, n, v, op_type="Reg", kind="const", width=w)
            elif op == "AddSub":
                _set(h, n, v, op_type="Logic", kind="addsub", width=w, latency=add_latency)
            elif op == "AddConst":
                _set(h, n, v, op_type="Logic", kind="addconst", width=w, latency=add_latency)
            elif op == "Mul":
                _set(h, n, v, op_type="Logic", kind="mul", width=w, latency=mul_latency)
            elif op == "ReLU":
                _set(h, n, v, op_type="Logic", kind="relu", width=w, latency=0)
            elif op == "Quantize":
                _set(h, n, v, op_type="Logic", kind="quantize", width=w, latency=0)
            elif op == "Lookup":
                _set(h, n, v, op_type="Logic", kind="lookup", width=w, latency=0)
            else:
                raise RuntimeError(f"unsupported Arch-IR op_type {op!r}")

        for s, t in g.edges:
            h.add_edge(new_id[s], new_id[t])

        # output projections become Port(out) vertices; provenance points to
        # the Arch vertex they project from
        prog = g.pmap.get("arch", {})
        for proj in prog.get("outputs", []):
            arch_src = proj["vertex_id"]
            src_v = new_id[arch_src]
            src_w = h.pmap[src_v]["width"]
            port = h.add_vx()
            _set(h, port, arch_src, op_type="Port", direction="out", width=src_w)
            h.add_edge(src_v, port)

        return h

    from preservation.structural import make_preservations
    return Lowering(
        name=f"Arch -> RTL (mul={mul_latency}c, add={add_latency}c)",
        src=ARCH_IR, dst=RTL_IR, fn=_lower,
        preservations=make_preservations(src_ns="arch", dst_ns="rtl"),
    )


LOWER_ARCH_TO_RTL = make_lowering()
