"""The Graphite-emitted broadcast-add (interaction-block primitive), bit-exact.

The permutation-invariant interaction block adds a broadcast global vector
(pool -> dense) onto every per-particle feature. Rather than fuse that add into a
multi-input Alkaid kernel (whose flattened model_inp packing is fragile to
recover), Graphite emits the add itself: fixed-point align + add + requantise
(round-half-up + clip), matching Op-IR Add + edge-Quantize. Verified bit-exact
under verilator against a fixed-point reference, across mixed grids and signs.
"""
from __future__ import annotations

import shutil
import subprocess

import numpy as np
import pytest

from optimisation.emit import AddField, emit_bcast_add

verilator = shutil.which("verilator")
pytestmark = pytest.mark.skipif(verilator is None, reason="verilator not installed")

_SPECS = [  # (a_bits,a_frac,a_signed, b_bits,b_frac,b_signed, z_bits,z_frac,z_signed)
    (9, 4, True,  12, 8, True,  8, 6, True),
    (8, 6, False, 10, 4, True,  9, 5, True),
    (7, 3, True,  9,  6, False, 8, 4, False),
    (10, 8, True, 6,  2, False, 7, 5, True),
]


def _fields():
    fields, ao, bo, zo = [], 0, 0, 0
    for (ab, af, asg, bb, bf, bsg, zb, zf, zsg) in _SPECS:
        fields.append(AddField(ao, ab, af, asg, bo, bb, bf, bsg, zo, zb, zf, zsg))
        ao += ab; bo += bb; zo += zb
    return fields


def _py_add(a_raw, af, b_raw, bf, zf, zbits, zsigned):
    F = max(af, bf)
    s = (a_raw << (F - af)) + (b_raw << (F - bf))
    d = F - zf
    q = (s + (1 << (d - 1))) >> d if d > 0 else s << (-d)
    zhi = (1 << (zbits - 1)) - 1 if zsigned else (1 << zbits) - 1
    zlo = -(1 << (zbits - 1)) if zsigned else 0
    return max(zlo, min(zhi, q))


def _sx(raw, bits, signed):
    return raw - (1 << bits) if signed and (raw & (1 << (bits - 1))) else raw


def test_bcast_add_bit_exact(tmp_path) -> None:
    fields = _fields()
    (tmp_path / "badd.v").write_text(emit_bcast_add("badd", fields))
    (tmp_path / "sim_main.cpp").write_text(
        '#include "Vbadd.h"\n#include "verilated.h"\n#include <cstdio>\n#include <cstdint>\n'
        'static Vbadd* t;\nint main(int c,char**v){Verilated::commandArgs(c,v);'
        'unsigned long long a,b;scanf("%llu %llu",&a,&b);t=new Vbadd;t->a_in=a;t->b_in=b;'
        't->eval();printf("%llu\\n",(unsigned long long)t->z_out);delete t;return 0;}\n')
    obj = tmp_path / "obj"
    r = subprocess.run([verilator, "-Wall", "-Wno-fatal", "-Wno-WIDTHEXPAND",
        "-Wno-UNOPTFLAT", "--cc", "badd.v", "--exe", "sim_main.cpp", "--Mdir", str(obj)],
        cwd=tmp_path, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2500:]
    m = subprocess.run(["make", "-C", str(obj), "-f", "Vbadd.mk", "-j4"],
                       capture_output=True, text=True)
    assert m.returncode == 0, m.stderr[-2500:]

    rng = np.random.default_rng(0)
    for _ in range(300):
        a_word = b_word = want = 0
        for f in fields:
            ar = int(rng.integers(0, 1 << f.a_bits)); br = int(rng.integers(0, 1 << f.b_bits))
            a_word |= ar << f.a_off; b_word |= br << f.b_off
            z = _py_add(_sx(ar, f.a_bits, f.a_signed), f.a_frac,
                        _sx(br, f.b_bits, f.b_signed), f.b_frac,
                        f.z_frac, f.z_bits, f.z_signed)
            want |= (z & ((1 << f.z_bits) - 1)) << f.z_off
        out = subprocess.run([str(obj / "Vbadd")], input=f"{a_word} {b_word}\n",
                             capture_output=True, text=True)
        assert int(out.stdout.strip()) == want


def test_add_is_exact_when_no_rounding(tmp_path) -> None:
    """Output grid finer-or-equal to both inputs => the add is lossless."""
    f = AddField(0, 8, 4, True, 0, 8, 4, True, 0, 12, 5, True)  # z_frac 5 >= max(4,4)
    (tmp_path / "b1.v").write_text(emit_bcast_add("b1", [f]))
    (tmp_path / "sim_main.cpp").write_text(
        '#include "Vb1.h"\n#include "verilated.h"\n#include <cstdio>\n#include <cstdint>\n'
        'static Vb1* t;\nint main(int c,char**v){Verilated::commandArgs(c,v);'
        'unsigned long long a,b;scanf("%llu %llu",&a,&b);t=new Vb1;t->a_in=a;t->b_in=b;'
        't->eval();printf("%llu\\n",(unsigned long long)t->z_out);delete t;return 0;}\n')
    obj = tmp_path / "obj"
    subprocess.run([verilator, "-Wall", "-Wno-fatal", "-Wno-WIDTHEXPAND", "-Wno-UNOPTFLAT",
        "--cc", "b1.v", "--exe", "sim_main.cpp", "--Mdir", str(obj)],
        cwd=tmp_path, capture_output=True, text=True, check=True)
    subprocess.run(["make", "-C", str(obj), "-f", "Vb1.mk", "-j4"],
                   capture_output=True, text=True, check=True)
    for ar, br in [(3, -5), (-8, 7), (0, 0), (7, 7), (-8, -8)]:
        a_word = ar & 0xFF; b_word = br & 0xFF
        out = subprocess.run([str(obj / "Vb1")], input=f"{a_word} {b_word}\n",
                             capture_output=True, text=True)
        got = int(out.stdout.strip())
        if got & (1 << 11): got -= (1 << 12)
        assert got == (ar + br) << 1        # frac 4->5 shifts left by 1, exact
