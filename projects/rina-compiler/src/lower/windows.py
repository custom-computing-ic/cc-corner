"""
Window index-map builders for the Gather op (im2col, pool windows, flatten).

All maps are flat row-major on both sides: output element e of the Gather
reads input element index_map[e]. Row-major means these maps are valid
regardless of whether the producer tensor is carried as [H, W, C] geometry
(the Input Const) or as flattened-position [H*W, C] lanes (conv/pool layer
outputs) — the flat element order is identical by construction.

Window element order is kernel-position outermost, channel innermost —
(dh, dw, c) row-major — matching both Alkaid's extract_patches layout and
the row-major flatten of a Keras (kh, kw, C_in, C_out) kernel to
(kh*kw*C_in, C_out). The conv Gather output pairs with that kernel layout;
do not reorder either side independently.

A map entry of ``PAD`` (-1) means "a constant zero tap", used for 'same'
padding: Gather materialises it as a literal zero scalar (spatially) or a
zero-filled bus slot (folded), so padding costs no arithmetic.
"""
from ir.nn import conv2d_out_hw, same_pad_offsets

PAD = -1


def im2col_index_map(in_hw: list[int], channels: int, kernel_size: list[int],
                     strides: list[int], padding: str = "valid"
                     ) -> tuple[list[int], list[int]]:
    """Conv window gather: [H, W, C] -> [N_pos, kh*kw*C].

    Returns (index_map, out_shape). Lane p = oh*OW + ow (row-major output
    positions); within a lane, element (dh, dw, c) row-major. Overlapping
    windows repeat source indices — that is the point of Gather. Out-of-bounds
    taps under 'same' padding become ``PAD`` (constant zero), using Keras'
    asymmetric split.
    """
    H, W = in_hw
    kh, kw = kernel_size
    sh, sw = strides
    oh, ow = conv2d_out_hw(in_hw, kernel_size, strides, padding)
    if padding == "same":
        (top, _), (left, _) = same_pad_offsets(in_hw, kernel_size, strides)
    else:
        top = left = 0
    idx: list[int] = []
    for py in range(oh):
        for px in range(ow):
            for dh in range(kh):
                for dw in range(kw):
                    y = py * sh + dh - top
                    x = px * sw + dw - left
                    inside = 0 <= y < H and 0 <= x < W
                    for c in range(channels):
                        idx.append((y * W + x) * channels + c if inside else PAD)
    return idx, [oh * ow, kh * kw * channels]


def pool_index_map(in_hw: list[int], channels: int, pool_size: list[int],
                   strides: list[int]) -> tuple[list[int], list[int]]:
    """Pool window gather: [H, W, C] -> [N_pool, ph*pw, C] ('valid' sweep).

    Shared by MaxPool2D (MaxReduce) and AvgPool2D (SumReduce + pow2 scale).
    Returns (index_map, out_shape). The window axis is axis 1 so a per-lane
    reduce over axis 1 yields [N_pool, C] — a member reduction (axis > 0
    after the lane-axis carve), never a fold-axis reduction. 'valid' only:
    neither pool op can express its 'same' pad semantics (max needs the
    most-negative tap, average needs a per-window valid-tap divisor).
    """
    H, W = in_hw
    ph, pw = pool_size
    sh, sw = strides
    oh = (H - ph) // sh + 1
    ow = (W - pw) // sw + 1
    idx: list[int] = []
    for py in range(oh):
        for px in range(ow):
            for dh in range(ph):
                for dw in range(pw):
                    for c in range(channels):
                        idx.append(((py * sh + dh) * W + (px * sw + dw))
                                   * channels + c)
    return idx, [oh * ow, ph * pw, channels]


def flatten_index_map(n_elements: int) -> tuple[list[int], list[int]]:
    """Identity gather [..] -> [n]: row-major flatten is order-preserving,
    but the vertex still exists to carry the shape change + provenance."""
    return list(range(n_elements)), [n_elements]
