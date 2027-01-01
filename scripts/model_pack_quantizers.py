"""The model pack's weights, laid out as the engine's kernels read them (src/simd.ts).

int4 (k × n, k a multiple of 32, n of 16): weight = q · factor / 8 · scale (to the nearest int8 before the scale where a kernel
expands it), q in -8…7, an int8 factor per
block of 32 rows and column, a float32 scale per column. ".w": for each 16 columns, for each 32 rows, 272 bytes: the
16 columns' factors, then the q + 8, two a byte: values in the order (4 rows, 16 columns, 8 times), 32 to every 16
bytes, the first 16 in the low halves. ".sums": each column's sum of q · factor.
int8 (the codec): by rows, a float32 scale per row.
"""
import numpy as np

BLOCK = 32
COLUMNS = 16


def quantize4(w: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(q k × n, factors k/32 × n, scale n) of w, each block's factor searched for the least squared error."""
    k, n = w.shape
    if k % BLOCK or n % COLUMNS:
        raise ValueError(f"int4 needs multiples of {BLOCK} rows and {COLUMNS} columns, not {w.shape}")
    x = w.astype(np.float64).reshape(-1, BLOCK, n)
    top = np.take_along_axis(x, np.abs(x).argmax(1, keepdims=True), 1)  # to -8, the longer side
    scale = (np.abs(top).max(0, keepdims=True) / 127).astype(np.float32)  # the largest factor: 127
    scale[scale == 0] = 1
    y = x / scale  # what (q · factor + 4) >> 3 should be
    best = None
    for shrink in np.arange(1, 0.59, -0.04):
        factor = np.clip(np.round(top / scale * shrink * -1), -127, 127)
        step = np.where(factor == 0, 1, factor) / 8
        q = np.clip(np.round(y / step), -8, 7)
        error = ((value4(q, factor) - y) ** 2).sum(1, keepdims=True)
        if best is None:
            best = [q, factor, error]
        else:
            best = [np.where(error < best[2], a, b) for a, b in zip((q, factor, error), best)]
    return best[0].reshape(k, n).astype(np.int8), best[1][:, 0].astype(np.int8), scale.reshape(-1)


def value4(q: np.ndarray, factor: np.ndarray) -> np.ndarray:
    return np.floor((q * factor + 4) / 8)


def int4_tensors(quantized):
    q, factors, scale = quantized
    k, n = q.shape
    # [column group][block][8 × 4 rows][16 columns][4 rows]
    u = (q + 8).astype(np.uint8).reshape(k // BLOCK, BLOCK // 4, 4, n // COLUMNS, COLUMNS).transpose(3, 0, 1, 4, 2)
    halves = u.reshape(n // COLUMNS, k // BLOCK, BLOCK * COLUMNS // 32, 2, 16)
    packed = (halves[..., 0, :] | halves[..., 1, :] << 4).reshape(n // COLUMNS, k // BLOCK, -1)
    heads = factors.reshape(k // BLOCK, n // COLUMNS, COLUMNS).transpose(1, 0, 2).view(np.uint8)
    values = q.astype(np.int32) * np.repeat(factors, BLOCK, 0)
    yield "w", np.concatenate([heads, packed], 2), [k, n]
    yield "scale", scale.astype("<f4"), [n]
    yield "sums", values.sum(0).astype("<i4"), [n]


def int8_rows(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(int8 by rows, a float32 scale per row)."""
    scale = np.maximum(np.abs(w).max(1) / 127, 1e-12).astype("<f4")
    return np.clip(np.round(w / scale[:, None]), -127, 127).astype(np.int8), scale
