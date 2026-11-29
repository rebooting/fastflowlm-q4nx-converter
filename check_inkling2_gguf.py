#!/usr/bin/env python3
"""Check Inkling-2-Mini language GGUF headers against the FastFlowLM Q4NX recipe."""

import argparse
import os
import struct
import sys
from pathlib import Path


# GGUF v2/v3 layout: https://github.com/ggml-org/ggml/blob/master/docs/gguf.md
SCALAR_FORMATS = dict(enumerate("BbHhIif?"))
SCALAR_FORMATS.update({10: "Q", 11: "q", 12: "d"})
STRING, ARRAY = 8, 9
QUANT_TYPES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1",
    8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K",
    14: "Q6_K", 15: "Q8_K", 20: "IQ4_NL", 23: "IQ4_XS", 30: "BF16",
}
LAYER_COUNT = 24
ARCHITECTURES = {"inkling2_loop", "inkling2", "inkling-2"}

# Tensor families in configs/inkling2_loop.json. Shapes below use GGUF dimension order.
Q4_K_SHAPES = {
    "attn_q.weight": (2304, 3072),
    "attn_k.weight": (2304, 1024),
    "attn_v.weight": (2304, 1024),
    "attn_output.weight": (3072, 2304),
    "attn_gate.weight": (2304, 3072),
    "attn_rel.weight": (2304, 384),
    "ffn_gate_up_exps.weight": (2304, 2304, 128),
}
COMMON_LAYER_TENSORS = (
    "attn_sink_proj.weight", "attn_q_clip.weight", "attn_rel_clip.weight", "attn_rel_bias.weight",
    "attn_k_conv.weight", "attn_v_conv.weight", "attn_post_conv.weight", "ffn_post_conv.weight",
    "ffn_res_query.weight", "ffn_norm.weight", "ffn_gate_inp.weight", "exp_probs_b.bias",
)
GLOBAL_LAYER_TENSORS = (
    "attn_k_conv_proj.weight", "attn_v_conv_proj.weight",
    "attn_q_inp_norm.weight", "attn_k_inp_norm.weight", "attn_v_inp_norm.weight",
)


class HeaderReader:
    def __init__(self, stream):
        self.stream = stream
        self.size = os.fstat(stream.fileno()).st_size
        if self.read(4) != b"GGUF":
            raise ValueError("file does not have GGUF magic bytes")
        version = self.read(4)
        if int.from_bytes(version, "little") in (2, 3):
            self.order = "<"
            self.version = int.from_bytes(version, "little")
        elif int.from_bytes(version, "big") == 3:
            self.order = ">"
            self.version = 3
        else:
            raise ValueError("unsupported GGUF version (expected v2 or v3)")

    def read(self, size):
        data = self.stream.read(size)
        if len(data) != size:
            raise ValueError("unexpected end of GGUF headers")
        return data

    def skip(self, size):
        end = self.stream.tell() + size
        if end > self.size:
            raise ValueError("unexpected end of GGUF headers")
        self.stream.seek(end)

    def unpack(self, fmt):
        return struct.unpack(self.order + fmt, self.read(struct.calcsize(self.order + fmt)))

    def string(self, limit):
        size, = self.unpack("Q")
        if size > limit:
            raise ValueError(f"GGUF header string exceeds {limit} bytes")
        return self.read(size).decode("utf-8")

    def skip_values(self, kind, count=1, depth=0):
        if kind in SCALAR_FORMATS:
            self.skip(count * struct.calcsize(self.order + SCALAR_FORMATS[kind]))
        elif kind == STRING:
            for _ in range(count):
                length, = self.unpack("Q")
                self.skip(length)
        elif kind == ARRAY and depth < 16:
            for _ in range(count):
                element_type, length = self.unpack("IQ")
                self.skip_values(element_type, length, depth + 1)
        else:
            raise ValueError(f"unsupported GGUF metadata type or nesting (type {kind})")

    def inspect(self):
        tensor_count, metadata_count = self.unpack("QQ")
        metadata = {}
        for _ in range(metadata_count):
            key = self.string(65535)
            kind, = self.unpack("I")
            if key == "general.architecture" and kind == STRING:
                metadata[key] = self.string(65535)
            elif (key == "split.count" or key.endswith(".block_count")) and kind in (0, 2, 4, 10):
                metadata[key], = self.unpack(SCALAR_FORMATS[kind])
            else:
                self.skip_values(kind)

        tensors = {}
        for _ in range(tensor_count):
            name = self.string(64)
            ndim, = self.unpack("I")
            if not 1 <= ndim <= 4:
                raise ValueError(f"{name}: invalid tensor dimension count {ndim}")
            shape = self.unpack("Q" * ndim)
            kind, _offset = self.unpack("IQ")
            if name in tensors:
                raise ValueError(f"duplicate tensor {name}")
            tensors[name] = (kind, shape)
        return metadata, tensors


def expected_tensors():
    expected = {name: (None, None) for name in (
        "token_embd.weight", "token_embd_norm.weight", "output_res_query.weight", "output_norm.weight",
    )}
    expected["token_embd.weight"] = (None, (2304, 201024))
    expected["output.weight"] = (8, (2304, 201024))
    for layer in range(LAYER_COUNT):
        prefix = f"blk.{layer}."
        expected.update({prefix + name: (12, shape) for name, shape in Q4_K_SHAPES.items()})
        expected[prefix + "ffn_down_exps.weight"] = (30, (1152, 2304, 128))
        names = list(COMMON_LAYER_TENSORS)
        names.extend(GLOBAL_LAYER_TENSORS if layer % 6 == 5 else ("attn_norm.weight",))
        if layer > 0:
            names.append("attn_res_query.weight")
        if 6 <= layer < 18:
            names.append("loop_msg_query.weight")
            names.extend(f"loop_{gate}_ctrl_{part}.weight"
                         for gate in ("q", "k", "v", "ffn") for part in ("down", "forget", "gain"))
        expected.update({prefix + name: (None, None) for name in names})
    return expected


def tensor_type_name(kind):
    return QUANT_TYPES.get(kind, f"GGML type {kind}")


def recipe_errors(tensors):
    expected = expected_tensors()
    valid_layers = {str(layer) for layer in range(LAYER_COUNT)}
    layer_suffixes = {name.split(".", 2)[2] for name in expected if name.startswith("blk.")}
    for name, (required_type, required_shape) in expected.items():
        if name not in tensors:
            yield f"{name}: missing"
            continue
        kind, shape = tensors[name]
        if required_type is not None and kind != required_type:
            yield f"{name}: {tensor_type_name(kind)}, expected {tensor_type_name(required_type)}"
        if required_shape is not None and shape != required_shape:
            yield f"{name}: GGUF shape {shape}, expected {required_shape}"
    for name in sorted(tensors.keys() - expected.keys()):
        # Some mapped tensors are only required by the engine on specific layers.
        parts = name.split(".", 2)
        if (len(parts) == 3 and parts[0] == "blk" and parts[1] in valid_layers
                and parts[2] in layer_suffixes):
            continue
        yield f"{name}: unexpected tensor for the Inkling-2-Mini language model"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gguf", type=Path, help="path to the language model GGUF")
    args = parser.parse_args()
    try:
        with args.gguf.open("rb") as stream:
            reader = HeaderReader(stream)
            metadata, tensors = reader.inspect()
    except (OSError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2

    arch = metadata.get("general.architecture", "<missing>")
    print(f"GGUF v{reader.version}, architecture {arch}, {len(tensors)} tensors")
    if arch.lower() not in ARCHITECTURES:
        print("FAIL: expected the Inkling-2-Mini language architecture (inkling2_loop)")
        return 1
    if metadata.get("split.count", 1) > 1:
        print("FAIL: this is a split GGUF. The stock converter expects one complete file.")
        return 1

    errors = list(recipe_errors(tensors))
    layer_count = metadata.get(f"{arch}.block_count", LAYER_COUNT)
    if layer_count != LAYER_COUNT:
        errors.insert(0, f"block count: {layer_count}, expected {LAYER_COUNT}")
    if errors:
        print(f"FAIL: {len(errors)} mismatches with the Inkling-2-Mini recipe")
        for error in errors[:20]:
            print(f"  {error}")
        if len(errors) > 20:
            print(f"  ... and {len(errors) - 20} more")
        return 1

    print("PASS: GGUF headers match the Inkling-2-Mini Q4NX recipe.")
    print("Checked names, required quantized types and matrix shapes. Tensor data was not read.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
