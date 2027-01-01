"""sea-g2p's dictionary (SEAP v2) for the model pack: Vietnamese + English entries only, in the compact form that
the engine's sea-g2p searches as it is (scripts/sea-g2p-wasm, src/core/compact.rs has the layout): 11 MB, not 63.

Rows are sorted; each key and value is stored as the number of bytes it shares with the row before's, then the rest,
as symbols: a byte the text uses stands for itself, the others for the pairs of symbols found most often.
"""
import struct

import numpy as np

BLOCK = 32
HEADER = 48


def read(data: bytes):
    """(merged rows, common rows) of a SEAP file: lists of (key, phonemes…) as bytes."""
    if data[:4] != b"SEAP":
        raise ValueError("not a SEAP file")
    version, strings, merged, common, offsets_at, merged_at, common_at = struct.unpack("<7I", data[4:32])
    base = 48 if version >= 2 else 32
    offsets = np.frombuffer(data, "<u4", strings, offsets_at).tolist()
    pool = [data[base + o : data.index(b"\0", base + o)] for o in offsets]
    table = lambda count, at, width: np.frombuffer(data, "<u4", count * width, at).reshape(count, width).tolist()
    return [[tuple(pool[i] for i in row) for row in table(*t)] for t in ((merged, merged_at, 2), (common, common_at, 3))]


def shared(a: bytes, b: bytes) -> int:
    n, most = 0, min(len(a), len(b), 255)
    while n < most and a[n] == b[n]:
        n += 1
    return n


def front_code(rows) -> tuple[bytes, bytes]:
    """The shared lengths (2 bytes a row) and what is left of the keys and values, NUL-terminated."""
    lengths, text, key, value = bytearray(), bytearray(), b"", b""
    for i, (k, *phonemes) in enumerate(rows):
        v = b"\t".join(phonemes)
        if i and not k > rows[i - 1][0]:
            raise ValueError("dictionary keys are not sorted")
        if any(b"\t" in p for p in phonemes):
            raise ValueError("dictionary: a tab in the phonemes")
        a, b = (shared(k, key), shared(v, value)) if i % BLOCK else (0, 0)
        lengths += bytes([a, b])
        text += k[a:] + b"\0" + v[b:] + b"\0"
        key, value = k, v
    return bytes(lengths), bytes(text)


def merge(x: np.ndarray, first: int, second: int, symbol: int) -> np.ndarray:
    """Every (first, second) of x, from the left, as `symbol`."""
    at = np.flatnonzero((x[:-1] == first) & (x[1:] == second))
    if first == second and at.size:  # in a run, every other one
        run = np.cumsum(np.concatenate([[True], np.diff(at) != 1]))
        starts = np.concatenate([[0], np.flatnonzero(np.diff(run)) + 1])
        at = at[(np.arange(at.size) - starts[run - 1]) % 2 == 0]
    x = x.copy()
    x[at] = symbol
    return np.delete(x, at + 1)


def symbols_of(text: np.ndarray) -> list[tuple[int, int, int]]:
    """The byte values the text does not use, each for the most frequent pair of symbols then (on a sample of the text)."""
    step = max(1, text.size // 16)
    sample = np.concatenate([text[i : i + max(step // 2, 1)] for i in range(0, text.size, step)])
    merges = []
    for symbol in sorted(set(range(1, 256)) - set(np.unique(text).tolist())):
        inside = (sample[:-1] != 0) & (sample[1:] != 0)
        counts = np.bincount((sample[:-1] * 256 + sample[1:])[inside], minlength=65536)
        first, second = divmod(int(counts.argmax()), 256)
        if counts.max() < 2:
            break
        merges.append((first, second, symbol))
        sample = merge(sample, first, second, symbol)
    return merges


def pack(tables) -> bytes:
    coded = [front_code(rows) for rows in tables]
    text = np.frombuffer(b"".join(t for _, t in coded), np.uint8).astype(np.int32)
    merges = symbols_of(text)
    expansion = [bytes([c]) for c in range(256)]
    for first, second, symbol in merges:
        text = merge(text, first, second, symbol)
        expansion[symbol] = expansion[first] + expansion[second]

    # The strings again, by their NULs: 2 a row, in both tables.
    ends = np.flatnonzero(text == 0) + 1
    split = int(ends[2 * len(tables[0]) - 1])
    out, at, header = bytearray(HEADER), 0, []

    def add(data: bytes) -> int:
        nonlocal out
        out += bytes(-len(out) % 4)
        out += data
        return len(out) - len(data)

    for rows, (lengths, _), part in zip(tables, coded, (text[:split], text[split:])):
        starts = np.concatenate([[0], np.flatnonzero(part == 0) + 1])[: 2 * len(rows)]
        blocks = add(starts[:: 2 * BLOCK].astype("<u4").tobytes())
        header += [blocks, add(lengths), add(part.astype(np.uint8).tobytes())]
    offsets = np.cumsum([0] + [len(e) for e in expansion]).astype("<u2")
    symbols = add(offsets.tobytes() + b"".join(expansion))
    out[:HEADER] = b"SEAC" + struct.pack("<11I", 1, BLOCK, *map(len, tables), *header, symbols)
    return bytes(out)


def unpack(data: bytes):
    """The rows of a compact dictionary, as `read` gives them: to check `pack`."""
    magic, version, block, *head = struct.unpack("<4s11I", data[:HEADER])
    if magic != b"SEAC" or version != 1:
        raise ValueError("not a compact dictionary")
    counts, places, symbols = head[:2], (head[2:5], head[5:8]), head[8]
    offsets = np.frombuffer(data, "<u2", 257, symbols).tolist()
    expansion = [data[symbols + 514 + a : symbols + 514 + b] for a, b in zip(offsets, offsets[1:])]
    tables = []
    for count, (blocks, lengths, at) in zip(counts, places):
        starts = np.frombuffer(data, "<u4", -(-count // block), blocks).tolist()
        rows, key, value, origin = [], b"", b"", at
        for r in range(count):
            if r % block == 0 and at != origin + starts[r // block]:
                raise ValueError("dictionary: block offsets")
            strings = []
            for before, keep in zip((key, value), data[lengths + 2 * r : lengths + 2 * r + 2]):
                end = data.index(b"\0", at)
                strings.append(before[:keep] + b"".join([expansion[c] for c in data[at:end]]))
                at = end + 1
            key, value = strings
            rows.append((key, *value.split(b"\t")))
        tables.append(rows)
    return tables
