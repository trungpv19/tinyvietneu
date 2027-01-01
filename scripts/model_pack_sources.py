"""The files the model pack is built from, and their tensors by what they do in the graphs."""
import numpy as np
import onnx

SOURCES = {  # (file, sha256). All Apache-2.0, see NOTICE.
    "prefill": ("vieneu_prefill.onnx", "c6a80dabf67c820de798f8deb7d4e0f37d81b5d76e33fbe20ab5a67f2d371f4e"),
    "acoustic": ("vieneu_acoustic_cached.onnx", "f631e3387c788c3d8b9a5ac5df94952af5bc4c4d1049ff8a751e76a246fff2d4"),
    "codecMeta": ("codec_browser_onnx_meta.json", "3e291c883bb7d11ff2fe8e964e3e495519760358859f35c951254c7741592731"),
    "codec": ("moss_audio_tokenizer_decode_step.onnx", "9527c86a29e1837edec1f74db57d5eeaadb3a715af3382703566460afed25855"),
    "codecData": ("moss_audio_tokenizer_decode_shared.data", "e69d52e0f4e84ca27850557ee54face46632d3a5a16c89bd246c7c408466dcad"),
    "dictionary": ("sea_g2p.bin", "4346e690d0711ebc5231e7a42c5c88aaf6e40377e894b4617c018fd81c6f4096"),
    "heads": ("vieneu_v3_heads.npz", "fb22484baa424bbb775133a6e5f0d00d6299b2b256fbe3312a864b85b9aed01e"),
    "backbone": ("vieneu_backbone_shared.data", "bb683925f7c8d826fadca4f8a0252ae4d5fc5b7837c14f6857e18f4c6666588d"),
}
TYPES = {1: "<f4", 2: np.uint8, 3: np.int8}

class OnnxTensors:
    def __init__(self, graph: bytes, external: bytes = b"") -> None:
        self.graph = onnx.load_from_string(graph).graph
        self.external = np.frombuffer(external, np.uint8)
        self.tensors = {i.name: i for i in self.graph.initializer}
        for n in self.graph.node:
            if n.op_type == "Constant":
                self.tensors.update({n.output[0]: a.t for a in n.attribute if a.name == "value"})

    def value(self, name: str) -> np.ndarray:
        t = self.tensors[name]
        if t.data_location != onnx.TensorProto.EXTERNAL:
            return onnx.numpy_helper.to_array(t)
        e = {x.key: x.value for x in t.external_data}
        at = int(e.get("offset", 0))
        return self.external[at : at + int(e["length"])].view(TYPES[t.data_type]).reshape(list(t.dims))

    def constant(self, dims: list[int]) -> np.ndarray:
        """The only float tensor of these dimensions."""
        [name] = [n for n, t in self.tensors.items() if list(t.dims) == dims and t.data_type == 1]
        return self.value(name)

    def gathered(self, columns: int) -> np.ndarray:
        """The table a Gather reads: the position embedding."""
        [name] = {n.input[0] for n in self.graph.node if n.op_type == "Gather" and n.input[0] in self.tensors and list(self.tensors[n.input[0]].dims)[1:] == [columns]}
        return self.value(name)

    def int8_matrix(self, produces) -> tuple[np.ndarray, np.ndarray]:
        """(int8 k × n, a float32 scale per column) of the MatMulInteger whose output's name `produces` accepts."""
        node = next(n for n in self.graph.node if n.op_type == "MatMulInteger" and produces(n.output[0]))
        w = self.value(node.input[1])
        if self.value(node.input[3]).any():
            raise ValueError(f"{node.input[1]} has a zero point")
        scale = self.value(node.input[1].removesuffix("_quantized") + "_scale").reshape(-1)
        return w, np.broadcast_to(scale, w.shape[1]).astype("<f4")

    # The codec's decoder (src/moss.ts): its matrices in the order the graph multiplies by them.

    def codec_matrices(self, spec: dict) -> dict[str, np.ndarray]:
        products = [self.value(n.input[1]) for n in self.graph.node if n.op_type == "MatMul" and n.input[1] in self.tensors]
        layers: dict[int, int] = {}
        for c in spec["attention_caches"]:
            layers[c["decoder_index"]] = max(layers.get(c["decoder_index"], 0), c["layer_index"] + 1)
        names = []
        for stage, d in enumerate(sorted(layers)):
            names += [f"{stage}.input", *(f"{stage}.{l}.{m}" for l in range(layers[d]) for m in ("qkv", "o", "ffn0", "ffn2")), f"{stage}.output"]
        if len(names) != len(products):
            raise ValueError(f"codec: {len(products)} products, expected {len(names)}")
        convs = [n for n in self.graph.node if n.op_type == "Conv"]
        if len(convs) != 17:
            raise ValueError("codec: unexpected convolutions")
        return {"quantOut": self.value(convs[16].input[1])[:, :, 0].T, **dict(zip(names, products))}

    def codec_vectors(self, spec: dict) -> dict[str, np.ndarray]:
        convs = [n for n in self.graph.node if n.op_type == "Conv"]
        out = {"quantOutBias": self.value(convs[16].input[2])}
        for q in range(16):
            if convs[q].input[2] != f"model.quantizer.quantizers.{q}.out_proj.bias":
                raise ValueError("codec: quantizers out of order")

            out |= {f"codebook.{q}": self.value(f"model.quantizer.quantizers.{q}.codebook.weight"), f"quantProj.{q}": self.value(convs[q].input[1]), f"quantBias.{q}": self.value(convs[q].input[2])}
        places = sorted({(c["decoder_index"], c["layer_index"]) for c in spec["attention_caches"]})
        stages = sorted({d for d, _ in places})
        for d, l in places:
            pre, name = f"model.decoder.{d}.transformer.layers.{l}", f"{stages.index(d)}.{l}"
            for short, tensor in {"ln1.w": "norm1.weight", "ln1.b": "norm1.bias", "ln2.w": "norm2.weight", "ln2.b": "norm2.bias", "scale1": "layer_scale_1.scale", "scale2": "layer_scale_2.scale"}.items():
                out[f"{name}.{short}"] = self.value(f"{pre}.{tensor}")
        return out
