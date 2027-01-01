"""Builds the model pack: VieNeu v3 Turbo's weights as the engine keeps them in memory (int4 / int8), in gzip shards.

  python scripts/build-model-pack.py .test-data [--out models]

Writes models/tinyvieneu-v1-N.bin.gz and src/assets/model-pack.json (where each tensor is). The engine copies the
tensors into WebAssembly memory as they are (src/model-pack.ts); model_pack_quantizers.py has their layouts.
Needs numpy and onnx.
"""
import argparse
import gzip
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import model_pack_dictionary as dictionary
from model_pack_quantizers import int4_tensors, int8_rows, quantize4
from model_pack_sources import OnnxTensors, SOURCES

VERSION = 1  # raise it with any change of format once a pack is published: stores keep shards by name
SHARD = 20_000_000  # raw bytes: what the page holds at once to check a download and unpack it
MAX_GZIPPED = 45_000_000
ROOT = Path(__file__).resolve().parent.parent
sha256 = lambda b: hashlib.sha256(b).hexdigest()
f32 = lambda a: np.ascontiguousarray(a, "<f4")


class Pack:
    """Tensors in the order the engine reads them."""

    def __init__(self) -> None:
        self.shards: list[bytearray] = []
        self.tensors: list[dict] = []

    def shard(self) -> None:
        self.shards.append(bytearray())

    def add(self, part: str, name: str, data: np.ndarray | bytes, shape=None) -> None:
        shape = list(data.shape if shape is None else shape)
        data = data if isinstance(data, bytes) else data.tobytes()
        if self.shards[-1] and len(self.shards[-1]) + len(data) > SHARD:
            self.shard()
        shard = self.shards[-1]
        shard += bytes(-len(shard) % 16)
        self.tensors.append({"part": part, "name": name, "shape": shape, "shard": len(self.shards) - 1, "offset": len(shard), "length": len(data)})
        shard += data

    def add_int4(self, part: str, name: str, matrices: list[np.ndarray]) -> None:
        """Float matrices (k × n) that read the same input, side by side."""
        for suffix, a, shape in int4_tensors(quantize4(np.concatenate(matrices, 1))):
            self.add(part, f"{name}.{suffix}", a, shape)


def codec_stages(spec: dict) -> list[dict]:
    windows: dict[int, list[int]] = {}
    for c in spec["attention_caches"]:
        windows.setdefault(c["decoder_index"], []).append(c["context"])
    if any(len(set(w)) != 1 for w in windows.values()):
        raise ValueError("codec: windows differ within a transformer")
    return [{"layers": len(w), "context": w[0]} for _, w in sorted(windows.items())]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sources", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / "models")
    parser.add_argument("--manifest", type=Path, default=ROOT / "src/assets/model-pack.json")
    args = parser.parse_args()
    source = {}
    for name, (file, digest) in SOURCES.items():
        source[name] = (args.sources / file).read_bytes()
        if sha256(source[name]) != digest:
            raise SystemExit(f"{file}: not the expected version (sha256)")
    pack = Pack()
    pack.shard()

    rows = dictionary.read(source["dictionary"])
    compact = dictionary.pack(rows)
    if dictionary.unpack(compact) != rows:
        raise SystemExit("dictionary: entries changed")
    pack.add("dictionary", "seac", compact, [len(compact)])

    heads = np.load(args.sources / SOURCES["heads"][0], allow_pickle=False)
    for name in heads.files:
        if name != "audio_emb":
            pack.add("heads", name, f32(heads[name]))
    audio = heads["audio_emb"]  # codebooks × codes × H: a matrix of H inputs, a column a code
    pack.add_int4("heads", "audio_emb", [audio.reshape(-1, audio.shape[-1]).T])

    acoustic = OnnxTensors(source["acoustic"])
    for name in ("c.layers.0.norm1.weight", "c.layers.0.attn.q_norm.weight", "c.layers.0.attn.k_norm.weight", "c.layers.0.norm2.weight", "c.final_norm.weight"):
        pack.add("acoustic", name, f32(acoustic.value(name)))
    pack.add("acoustic", "positions", f32(acoustic.gathered(columns=768)))
    for name, modules in {"qkv": ["qkv"], "o": ["o_proj"], "gu": ["ff_gate", "ff_up"], "down": ["ff_down"]}.items():
        parts = [acoustic.int8_matrix(lambda out, m=m: f"/{m}/" in out) for m in modules]
        pack.add_int4("acoustic", name, [np.concatenate([w * s for w, s in parts], 1)])

    pack.shard()  # the codec's own: it goes to another worker whole
    codec = OnnxTensors(source["codec"], source["codecData"])
    spec = json.loads(source["codecMeta"])["streaming_decode"]
    for name, w in codec.codec_matrices(spec).items():
        q, scale = int8_rows(f32(w))
        pack.add("codec", f"{name}.w", q)
        pack.add("codec", f"{name}.scale", scale)
    for name, a in codec.codec_vectors(spec).items():
        pack.add("codec", name, f32(a))

    pack.shard()
    backbone = OnnxTensors(source["prefill"], source["backbone"])
    layers = 12
    pack.add("backbone", "norm", f32(backbone.value("c.norm.weight")))
    pack.add("backbone", "invFreq", f32(backbone.constant([1, 1, 32])).reshape(-1))
    for i in range(layers):
        for name, tensor in {"inNorm": "input_layernorm", "qNorm": "self_attn.q_norm", "kNorm": "self_attn.k_norm", "postNorm": "post_attention_layernorm"}.items():
            pack.add("backbone", f"{i}.{name}", f32(backbone.value(f"c.layers.{i}.{tensor}.weight")))
        for name, modules in {"qkv": ["q_proj", "k_proj", "v_proj"], "o": ["o_proj"], "gu": ["mlp/gate_proj", "mlp/up_proj"], "down": ["mlp/down_proj"]}.items():
            starts = [f"/{m}{f'_{i}' if i else ''}/" for m in modules]
            parts = [backbone.int8_matrix(lambda out, s=s: out.startswith(s)) for s in starts]
            pack.add_int4("backbone", f"{i}.{name}", [w * scale for w, scale in parts])

    with ThreadPoolExecutor(4) as pool:
        gz = list(pool.map(lambda s: gzip.compress(bytes(s), 9, mtime=0), pack.shards))
    args.out.mkdir(parents=True, exist_ok=True)
    manifest: dict = {"version": VERSION, "shards": [], "tensors": pack.tensors, "codec": codec_stages(spec)}
    for n, (data, packed) in enumerate(zip(pack.shards, gz), 1):
        if len(packed) > MAX_GZIPPED:
            raise SystemExit(f"shard {n}: {len(packed)} bytes, more than {MAX_GZIPPED}")
        file = f"tinyvieneu-v{VERSION}-{n}.bin.gz"
        (args.out / file).write_bytes(packed)
        manifest["shards"].append({"name": file, "bytes": len(packed), "sha256": sha256(packed), "rawBytes": len(data)})
        print(f"{file}: {len(packed) / 1e6:.1f} MB ({len(data) / 1e6:.1f} raw)")
    args.manifest.write_text(json.dumps(manifest, separators=(",", ":")) + "\n")
    sizes: dict = {}
    for t in pack.tensors:
        sizes[t["part"]] = sizes.get(t["part"], 0) + t["length"]
    print(f"total {sum(map(len, gz)) / 1e6:.1f} MB; in memory: " + ", ".join(f"{k} {v / 1e6:.1f}" for k, v in sizes.items()))


if __name__ == "__main__":
    main()
