"""
Pseudo-Verilog emit from an RTL-IR graph.

Generates a single-module structural-style Verilog text. NOT directly
synthesizable — combinational vs sequential semantics are simplified, no
clock/reset wiring, multi-cycle latency annotated as a comment rather than
implemented as pipeline registers. Demonstrates that the framework can
reach the right-hand "emit RTL/HLS" arrow of the pipeline diagram.

For real synthesis you'd lower this further (insert pipeline regs to
realize Logic.latency, wire clock/reset, narrow / extend for sign/zero
extension across width transitions, etc.).
"""
from __future__ import annotations
from heterograph import HGraph
from ir.rtl import RTL_IR


def _vp(g: HGraph, v: int) -> dict:
    """The 'rtl' pmap slice of vertex ``v`` (empty dict if absent)."""
    return g.pmap[v]


def _wire_name(v: int) -> str:
    """Canonical internal wire identifier for vertex ``v``."""
    return f"w{v}"


def emit_verilog(g: HGraph, module_name: str = "design") -> str:
    """Return a Verilog text representation of an RTL-IR graph."""
    rep = RTL_IR.validate(g)
    if not rep.ok:
        raise RuntimeError(f"cannot emit: graph does not conform to RTL-IR\n{rep}")

    # collect ports
    in_ports  = [v for v in g.vertices
                 if _vp(g, v).get("_type") == "Port"
                 and _vp(g, v).get("direction") == "in"]
    out_ports = [v for v in g.vertices
                 if _vp(g, v).get("_type") == "Port"
                 and _vp(g, v).get("direction") == "out"]

    lines: list[str] = []
    lines.append(f"// Generated from graphite RTL-IR")
    lines.append(f"// Vertices: {len(g.vertices)}, Wires: {len(g.edges)}")
    lines.append("// NOTE: pseudo-Verilog. Latencies annotated; no clock/reset.")
    lines.append("")
    # module header
    port_decls = []
    for v in in_ports:
        w = _vp(g, v)["width"]
        port_decls.append(f"input  wire signed [{w-1}:0] in_{v}")
    for v in out_ports:
        w = _vp(g, v)["width"]
        port_decls.append(f"output wire signed [{w-1}:0] out_{v}")
    lines.append(f"module {module_name} (")
    lines.append(",\n".join("    " + p for p in port_decls))
    lines.append(");")
    lines.append("")

    # internal wires
    for v in g.vertices:
        p = _vp(g, v)
        if p.get("_type") in ("Logic", "Reg") or (
            p.get("_type") == "Port" and p.get("direction") == "in"
        ):
            w = p["width"]
            kind = p.get("kind", p.get("direction", ""))
            lines.append(f"wire signed [{w-1}:0] {_wire_name(v)};  // {p['_type']}({kind})")
    lines.append("")

    # input port assignments (drive internal wire)
    for v in in_ports:
        lines.append(f"assign {_wire_name(v)} = in_{v};")
    lines.append("")

    # constants — placeholder zero (real weights would go here)
    for v in g.vertices:
        p = _vp(g, v)
        if p.get("_type") == "Reg" and p.get("kind") == "const":
            w = p["width"]
            lines.append(f"assign {_wire_name(v)} = {w}'sd0;  // const placeholder")
    lines.append("")

    # logic blocks
    for v in g.vertices:
        p = _vp(g, v)
        if p.get("_type") != "Logic":
            continue
        kind = p["kind"]
        lat = p.get("latency", 0)
        ins = list(g.in_vx(v))
        comment = f"  // latency={lat}c"
        if kind == "addsub":
            a, b = _wire_name(ins[0]), _wire_name(ins[1])
            lines.append(f"assign {_wire_name(v)} = {a} + {b};{comment}")
        elif kind == "mul":
            a, b = _wire_name(ins[0]), _wire_name(ins[1])
            lines.append(f"assign {_wire_name(v)} = {a} * {b};{comment}")
        elif kind == "addconst":
            a = _wire_name(ins[0])
            lines.append(f"assign {_wire_name(v)} = {a} + 0;{comment}  // addconst placeholder")
        elif kind == "relu":
            a = _wire_name(ins[0])
            lines.append(f"assign {_wire_name(v)} = ({a}[{p['width']-1}]) ? {p['width']}'sd0 : {a};{comment}")
        elif kind == "quantize":
            a = _wire_name(ins[0])
            lines.append(f"assign {_wire_name(v)} = {a};{comment}  // quantize placeholder")
        elif kind == "lookup":
            a = _wire_name(ins[0])
            lines.append(f"assign {_wire_name(v)} = {a};{comment}  // lookup-table (ROM) placeholder")
    lines.append("")

    # output port assignments
    for v in out_ports:
        ins = list(g.in_vx(v))
        lines.append(f"assign out_{v} = {_wire_name(ins[0])};")
    lines.append("")
    lines.append("endmodule")

    return "\n".join(lines) + "\n"


def emit_verilog_summary(g: HGraph) -> dict:
    """Stats on what would be emitted (without producing the full text)."""
    counts: dict[str, int] = {}
    total_lines = 0
    for v in g.vertices:
        op = _vp(g, v).get("_type")
        if op == "Logic":
            counts[_vp(g, v)["kind"]] = counts.get(_vp(g, v)["kind"], 0) + 1
        else:
            counts[op] = counts.get(op, 0) + 1
    total_assigns = sum(counts.get(k, 0) for k in ("mul", "addsub", "addconst", "relu", "quantize", "lookup"))
    return {
        "vertex_counts": counts,
        "estimated_assigns": total_assigns,
        "wires": len(g.edges),
    }
