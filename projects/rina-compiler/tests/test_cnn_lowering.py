"""
CNN compile path: Conv2D/MaxPool2D/Flatten through NN-IR -> Op-IR -> Arch-IR.

Two layers of gates:
  1. The window index maps against a direct loop-nest conv/pool reference
     (independent arithmetic — no shared index code).
  2. The full lowered Arch-IR, executed by evaluate_arch, bit-exact against
     the same reference on integer-valued weights/inputs with wide qints
     (no rounding anywhere, so exact float equality is the correct bar).

The Keras-anchored oracle (trained HGQ model, learned per-element edge
quantizers, emitted RTL) lives in the evaluation battery, not here.
"""
import numpy as np
import pytest
from heterograph import HGraph

from ir.nn import NN_IR
from ir.framework import stamp
from lower.nn_to_op import LOWER_NN_TO_OP
from lower.op_to_arch import LOWER_OP_TO_ARCH
from lower.windows import im2col_index_map, pool_index_map, flatten_index_map
from emit.alkaid import evaluate_arch

WIDE = {"signed": True, "int_bits": 16, "frac_bits": 8}


# ---------- reference implementations (independent loop nests) ---------------

def ref_conv2d(x, w4d, b, strides):
    """x [H,W,C], w4d [kh,kw,cin,cout], 'valid'."""
    H, W, C = x.shape
    kh, kw, _, cout = w4d.shape
    sh, sw = strides
    oh, ow = (H - kh) // sh + 1, (W - kw) // sw + 1
    y = np.zeros((oh, ow, cout))
    for oy in range(oh):
        for ox in range(ow):
            for co in range(cout):
                acc = b[co]
                for dh in range(kh):
                    for dw in range(kw):
                        for ci in range(C):
                            acc += x[oy * sh + dh, ox * sw + dw, ci] * w4d[dh, dw, ci, co]
                y[oy, ox, co] = acc
    return y


def ref_conv2d_same(x, w4d, b, strides):
    """x [H,W,C], 'same' padding with Keras' asymmetric split."""
    H, W, C = x.shape
    kh, kw, _, cout = w4d.shape
    sh, sw = strides
    oh, ow = -(-H // sh), -(-W // sw)
    pt = max(0, (oh - 1) * sh + kh - H) // 2
    pl = max(0, (ow - 1) * sw + kw - W) // 2
    y = np.zeros((oh, ow, cout))
    for oy in range(oh):
        for ox in range(ow):
            for co in range(cout):
                acc = b[co]
                for dh in range(kh):
                    for dw in range(kw):
                        iy, ix = oy * sh + dh - pt, ox * sw + dw - pl
                        if not (0 <= iy < H and 0 <= ix < W):
                            continue        # zero pad contributes nothing
                        for ci in range(C):
                            acc += x[iy, ix, ci] * w4d[dh, dw, ci, co]
                y[oy, ox, co] = acc
    return y


def ref_avgpool2d(x, pool, strides):
    """x [H,W,C], 'valid', divisor = exact tap count (Keras/Alkaid)."""
    H, W, C = x.shape
    ph, pw = pool
    sh, sw = strides
    oh, ow = (H - ph) // sh + 1, (W - pw) // sw + 1
    y = np.zeros((oh, ow, C))
    for oy in range(oh):
        for ox in range(ow):
            for c in range(C):
                y[oy, ox, c] = sum(x[oy * sh + dh, ox * sw + dw, c]
                                   for dh in range(ph)
                                   for dw in range(pw)) / (ph * pw)
    return y


def ref_leaky(x, alpha):
    return np.where(x > 0, x, alpha * x)


def ref_maxpool2d(x, pool, strides):
    """x [H,W,C], 'valid'."""
    H, W, C = x.shape
    ph, pw = pool
    sh, sw = strides
    oh, ow = (H - ph) // sh + 1, (W - pw) // sw + 1
    y = np.zeros((oh, ow, C))
    for oy in range(oh):
        for ox in range(ow):
            for c in range(C):
                y[oy, ox, c] = max(x[oy * sh + dh, ox * sw + dw, c]
                                   for dh in range(ph) for dw in range(pw))
    return y


# ---------- index-map builders ------------------------------------------------

@pytest.mark.parametrize("hw,c,k,s", [
    ([4, 4], 1, [2, 2], [1, 1]),      # overlapping windows
    ([8, 8], 1, [3, 3], [1, 1]),
    ([6, 6], 4, [2, 2], [2, 2]),      # strided, multi-channel
    ([5, 7], 3, [3, 2], [2, 1]),      # asymmetric everything
])
def test_im2col_index_map_matches_reference(hw, c, k, s):
    rng = np.random.default_rng(0)
    x = rng.integers(-8, 8, (*hw, c)).astype(float)
    idx, shape = im2col_index_map(hw, c, k, s)
    windows = x.reshape(-1)[idx].reshape(shape)   # [N_pos, kh*kw*C]
    # windows @ identity-ish kernel == conv with that kernel, for every basis
    kh, kw = k
    for co_probe in range(3):
        w4d = rng.integers(-3, 4, (kh, kw, c, 2)).astype(float)
        ref = ref_conv2d(x, w4d, np.zeros(2), s)
        got = (windows @ w4d.reshape(kh * kw * c, 2)).reshape(ref.shape)
        assert np.array_equal(got, ref)


@pytest.mark.parametrize("hw,c,p,s", [
    ([4, 4], 2, [2, 2], [2, 2]),
    ([3, 3], 4, [2, 2], [1, 1]),      # overlapping pool windows
    ([6, 4], 3, [3, 2], [1, 2]),
])
def test_pool_index_map_matches_reference(hw, c, p, s):
    rng = np.random.default_rng(1)
    x = rng.integers(-8, 8, (*hw, c)).astype(float)
    idx, shape = pool_index_map(hw, c, p, s)
    gathered = x.reshape(-1)[idx].reshape(shape)  # [N_pool, ph*pw, C]
    got = gathered.max(axis=1).reshape(ref_maxpool2d(x, p, s).shape)
    assert np.array_equal(got, ref_maxpool2d(x, p, s))


def test_flatten_index_map_is_identity():
    idx, shape = flatten_index_map(12)
    assert idx == list(range(12)) and shape == [12]


@pytest.mark.parametrize("hw,c,k,s", [
    ([6, 6], 1, [3, 3], [1, 1]),      # symmetric pad 1 each side
    ([8, 8], 2, [3, 3], [1, 1]),
    ([5, 5], 1, [2, 2], [1, 1]),      # asymmetric: total 1 -> before 0, after 1
    ([7, 5], 3, [4, 3], [2, 1]),      # strided + asymmetric both axes
])
def test_im2col_same_padding_matches_reference(hw, c, k, s):
    """'same' windows (with PAD taps) must reproduce Keras' asymmetric pad."""
    rng = np.random.default_rng(4)
    x = rng.integers(-8, 8, (*hw, c)).astype(float)
    idx, shape = im2col_index_map(hw, c, k, s, "same")
    kh, kw = k
    # PAD taps read as zero
    flat = np.concatenate([x.reshape(-1), [0.0]])
    gathered = flat[[i if i >= 0 else len(flat) - 1 for i in idx]].reshape(shape)
    for _ in range(3):
        w4d = rng.integers(-3, 4, (kh, kw, c, 2)).astype(float)
        ref = ref_conv2d_same(x, w4d, np.zeros(2), s)
        got = (gathered @ w4d.reshape(kh * kw * c, 2)).reshape(ref.shape)
        assert np.array_equal(got, ref)
        assert shape[0] == ref.shape[0] * ref.shape[1]


def test_avgpool_via_pool_map_matches_reference():
    rng = np.random.default_rng(5)
    x = rng.integers(-8, 8, (4, 4, 3)).astype(float)
    idx, shape = pool_index_map([4, 4], 3, [2, 2], [2, 2])
    gathered = x.reshape(-1)[idx].reshape(shape)          # [N, ph*pw, C]
    got = (gathered.sum(axis=1) / 4.0).reshape(2, 2, 3)
    assert np.array_equal(got, ref_avgpool2d(x, [2, 2], [2, 2]))


# ---------- full compile path --------------------------------------------------

def _nn(props):
    return dict(props)


def build_cnn_nn_graph():
    """Input[4,4,1] -> Conv2D(2, 2x2) -> ReLU -> MaxPool2D(2x2, s1)
    -> Flatten -> Dense(3) -> Output. Overlapping conv AND pool windows."""
    g = HGraph()
    def add(props, *ins):
        v = g.add_vx()
        g.pmap[v] = props
        for u in ins:
            g.add_edge(u, v)
        return v
    i = add(_nn({"_type": "Input", "shape": [4, 4, 1], "qint": WIDE}))
    c = add(_nn({"_type": "Conv2D", "in_channels": 1, "out_channels": 2,
                 "kernel_size": [2, 2], "strides": [1, 1], "has_bias": True,
                 "qint": WIDE}), i)
    r = add(_nn({"_type": "ReLU", "qint": WIDE}), c)
    m = add(_nn({"_type": "MaxPool2D", "pool_size": [2, 2],
                 "strides": [1, 1], "qint": WIDE}), r)
    f = add(_nn({"_type": "Flatten", "qint": WIDE}), m)
    d = add(_nn({"_type": "Dense", "in_features": 8, "out_features": 3,
                 "has_bias": True, "qint": WIDE}), f)
    add(_nn({"_type": "Output", "qint": WIDE}), d)
    return stamp(g, NN_IR)


def _stamp_random_int_weights(g_op, rng):
    """Integer-valued weights/biases (exact in fixed point, no rounding)."""
    for v in g_op.vertices:
        p = g_op.pmap[v]
        if p.get("_type") == "Const" and p.get("role") in ("weight", "bias"):
            n = int(np.prod(p["shape"]))
            p["values"] = [float(x) for x in rng.integers(-2, 3, n)]


def test_cnn_compile_path_bit_exact_vs_reference():
    g_nn = build_cnn_nn_graph()
    rep = NN_IR.validate(g_nn)
    assert rep.ok, str(rep)
    g_op = LOWER_NN_TO_OP.run(g_nn)        # profile + preservation gates
    rng = np.random.default_rng(7)
    _stamp_random_int_weights(g_op, rng)
    g_arch = LOWER_OP_TO_ARCH.run(g_op)    # profile + preservation gates

    # recover the stamped weights to drive the reference
    consts = {}
    for v in g_op.vertices:
        p = g_op.pmap[v]
        if p.get("_type") == "Const" and p.get("role") in ("weight", "bias"):
            consts[(p["provenance"], p["role"])] = np.array(p["values"])
    conv_v = [pv for (pv, role) in consts
              if role == "weight" and consts[(pv, "weight")].size == 8]
    dense_v = [pv for (pv, role) in consts
               if role == "weight" and consts[(pv, "weight")].size == 24]
    assert len(conv_v) == 1 and len(dense_v) == 1
    w_conv = consts[(conv_v[0], "weight")].reshape(2, 2, 1, 2)
    b_conv = consts[(conv_v[0], "bias")]
    w_dense = consts[(dense_v[0], "weight")].reshape(8, 3)
    b_dense = consts[(dense_v[0], "bias")]

    for trial in range(8):
        x = rng.integers(-4, 5, (4, 4, 1)).astype(float)
        y_conv = np.maximum(ref_conv2d(x, w_conv, b_conv, [1, 1]), 0.0)
        y_pool = ref_maxpool2d(y_conv, [2, 2], [1, 1])
        y = y_pool.reshape(-1) @ w_dense + b_dense
        got = evaluate_arch(g_arch, x.reshape(-1))
        assert np.array_equal(got, y), f"trial {trial}: {got} != {y}"


def build_ops_nn_graph():
    """Input[6,6,1] -> Conv2D(2,3x3,'same') -> LeakyReLU(0.25)
    -> AvgPool2D(2x2,s2) -> Flatten -> Dense(3) -> Output.

    Exercises the second batch: same-padding taps, an exact leaky slope, and
    the power-of-two average divisor. alpha = 0.25 keeps every product on the
    integer grid so exact equality is the right bar.
    """
    g = HGraph()
    def add(props, *ins):
        v = g.add_vx()
        g.pmap[v] = props
        for u in ins:
            g.add_edge(u, v)
        return v
    i = add(_nn({"_type": "Input", "shape": [6, 6, 1], "qint": WIDE}))
    c = add(_nn({"_type": "Conv2D", "in_channels": 1, "out_channels": 2,
                 "kernel_size": [3, 3], "strides": [1, 1], "padding": "same",
                 "has_bias": True, "qint": WIDE}), i)
    lr = add(_nn({"_type": "LeakyReLU", "alpha": 0.25, "qint": WIDE}), c)
    ap = add(_nn({"_type": "AvgPool2D", "pool_size": [2, 2],
                  "strides": [2, 2], "qint": WIDE}), lr)
    f = add(_nn({"_type": "Flatten", "qint": WIDE}), ap)
    d = add(_nn({"_type": "Dense", "in_features": 3 * 3 * 2,
                 "out_features": 3, "has_bias": True, "qint": WIDE}), f)
    add(_nn({"_type": "Output", "qint": WIDE}), d)
    return stamp(g, NN_IR)


def test_new_ops_compile_path_bit_exact_vs_reference():
    """same-padding + LeakyReLU + AvgPool through NN->Op->Arch, exact."""
    g_nn = build_ops_nn_graph()
    rep = NN_IR.validate(g_nn)
    assert rep.ok, str(rep)
    g_op = LOWER_NN_TO_OP.run(g_nn)
    rng = np.random.default_rng(11)
    # keep conv/dense weights integral; the slope Consts already carry values
    for v in sorted(g_op.vertices):
        p = g_op.pmap[v]
        if (p.get("_type") == "Const" and p.get("role") in ("weight", "bias")
                and p.get("values") is None):
            n = int(np.prod(p["shape"]))
            p["values"] = [float(x) for x in rng.integers(-2, 3, n)]
    g_arch = LOWER_OP_TO_ARCH.run(g_op)

    consts = {}
    for v in sorted(g_op.vertices):
        p = g_op.pmap[v]
        if p.get("_type") == "Const" and p.get("role") in ("weight", "bias"):
            consts.setdefault((p["provenance"], p["role"]), []).append(
                np.array(p["values"]))
    w_conv = next(a[0] for k, a in consts.items()
                  if k[1] == "weight" and a[0].size == 18).reshape(3, 3, 1, 2)
    b_conv = next(a[0] for k, a in consts.items()
                  if k[1] == "bias" and a[0].size == 2)
    w_dense = next(a[0] for k, a in consts.items()
                   if k[1] == "weight" and a[0].size == 54).reshape(18, 3)
    b_dense = next(a[0] for k, a in consts.items()
                   if k[1] == "bias" and a[0].size == 3)

    for trial in range(6):
        x = rng.integers(-4, 5, (6, 6, 1)).astype(float)
        y = ref_conv2d_same(x, w_conv, b_conv, [1, 1])
        y = ref_leaky(y, 0.25)
        y = ref_avgpool2d(y, [2, 2], [2, 2])
        y = y.reshape(-1) @ w_dense + b_dense
        got = evaluate_arch(g_arch, x.reshape(-1))
        assert np.array_equal(got, y), f"trial {trial}: {got} != {y}"


def test_avgpool_rejects_non_pow2_window():
    """A 3x3 mean (1/9) is not a post-sum shift — must raise, not approximate."""
    g = HGraph()
    def add(props, *ins):
        v = g.add_vx()
        g.pmap[v] = props
        for u in ins:
            g.add_edge(u, v)
        return v
    i = add(_nn({"_type": "Input", "shape": [6, 6, 1], "qint": WIDE}))
    a = add(_nn({"_type": "AvgPool2D", "pool_size": [3, 3],
                 "strides": [3, 3], "qint": WIDE}), i)
    f = add(_nn({"_type": "Flatten", "qint": WIDE}), a)
    d = add(_nn({"_type": "Dense", "in_features": 4, "out_features": 2,
                 "has_bias": True, "qint": WIDE}), f)
    add(_nn({"_type": "Output", "qint": WIDE}), d)
    stamp(g, NN_IR)
    with pytest.raises(Exception, match="not a power of two"):
        LOWER_NN_TO_OP.run(g)


def test_leaky_relu_is_exact_at_zero_and_negatives():
    """Spot-check the algebraic identity at the kink and below it."""
    g = HGraph()
    def add(props, *ins):
        v = g.add_vx()
        g.pmap[v] = props
        for u in ins:
            g.add_edge(u, v)
        return v
    i = add(_nn({"_type": "Input", "shape": [5], "qint": WIDE}))
    lr = add(_nn({"_type": "LeakyReLU", "alpha": 0.25, "qint": WIDE}), i)
    d = add(_nn({"_type": "Dense", "in_features": 5, "out_features": 1,
                 "has_bias": False, "qint": WIDE}), lr)
    add(_nn({"_type": "Output", "qint": WIDE}), d)
    stamp(g, NN_IR)
    g_op = LOWER_NN_TO_OP.run(g)
    # identity read-out: a single 1.0 weight per input, one output at a time
    for probe in range(5):
        for v in sorted(g_op.vertices):
            p = g_op.pmap[v]
            if p.get("_type") == "Const" and p.get("role") == "weight" \
                    and int(np.prod(p["shape"])) == 5:
                p["values"] = [1.0 if k == probe else 0.0 for k in range(5)]
        g_arch = LOWER_OP_TO_ARCH.run(g_op)
        x = np.array([-4.0, -0.25, 0.0, 0.25, 4.0])
        got = evaluate_arch(g_arch, x)
        assert got[0] == ref_leaky(x, 0.25)[probe], (probe, got, x)


def test_gather_is_free_wiring_at_arch():
    """A Flatten (identity Gather) must cost zero Arch-IR vertices — the
    proof that Gather is pure aliasing rather than emitted arithmetic."""

    def build(with_flatten: bool):
        """Same arithmetic both ways: 8 inputs -> Dense(8->3). One route
        arrives already flat, the other through a [4,2] Flatten."""
        g = HGraph()
        def add(props, *ins):
            v = g.add_vx()
            g.pmap[v] = props
            for u in ins:
                g.add_edge(u, v)
            return v
        shape = [4, 2] if with_flatten else [8]
        prev = add(_nn({"_type": "Input", "shape": shape, "qint": WIDE}))
        if with_flatten:
            prev = add(_nn({"_type": "Flatten", "qint": WIDE}), prev)
        d = add(_nn({"_type": "Dense", "in_features": 8, "out_features": 3,
                     "has_bias": True, "qint": WIDE}), prev)
        add(_nn({"_type": "Output", "qint": WIDE}), d)
        return stamp(g, NN_IR)

    counts = []
    for wf in (False, True):
        g_op = LOWER_NN_TO_OP.run(build(wf))
        _stamp_random_int_weights(g_op, np.random.default_rng(0))
        gathers = [v for v in g_op.vertices
                   if g_op.pmap[v].get("_type") == "Gather"]
        assert len(gathers) == (1 if wf else 0)
        g_arch = LOWER_OP_TO_ARCH.run(g_op)
        if wf:
            flat_prov = g_op.pmap[gathers[0]]["provenance"]
            assert not [v for v in g_arch.vertices
                        if g_arch.pmap[v].get("provenance")
                        == flat_prov], "Gather emitted Arch-IR vertices"
        counts.append(len(g_arch.vertices))
    # Same [4,2]->8-element dense either way: the Flatten adds no hardware.
    assert counts[0] == counts[1]
