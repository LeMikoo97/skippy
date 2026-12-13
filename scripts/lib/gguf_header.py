"""Read what a model was trained for from its GGUF header, without loading the weights."""

import struct

# Value types of a fixed size, as struct formats; strings and arrays carry their own lengths.
FIXED = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
STRING, ARRAY = 8, 9


def read(stream, fmt):
    size = struct.calcsize("<" + fmt)
    data = stream.read(size)
    if len(data) != size:
        raise ValueError("truncated GGUF header")
    return struct.unpack("<" + fmt, data)[0]


def string(stream):
    length = read(stream, "Q")
    data = stream.read(length)
    if len(data) != length:
        raise ValueError("truncated GGUF header")
    return data.decode("utf-8")


def value(stream, kind):
    """A scalar or string value; an array is skipped, as none is needed here and the
    tokenizer's hold every token in the vocabulary."""
    if kind in FIXED:
        return read(stream, FIXED[kind])
    if kind == STRING:
        return string(stream)
    if kind != ARRAY:
        raise ValueError(f"unknown GGUF value type {kind}")
    item, length = read(stream, "I"), read(stream, "Q")
    if item in FIXED:
        stream.seek(struct.calcsize("<" + FIXED[item]) * length, 1)
    else:
        for _ in range(length):
            value(stream, item)
    return None


def trained_context(path):
    """`<architecture>.context_length`: the longest sequence the model was trained on.
    For a split model, the first shard holds the header."""
    with open(path, "rb") as stream:
        if stream.read(4) != b"GGUF" or read(stream, "I") not in (2, 3):
            raise ValueError(f"{path} is not a GGUF v2 or v3 file")
        read(stream, "Q")
        architecture, lengths = None, {}
        for _ in range(read(stream, "Q")):
            key, kind = string(stream), read(stream, "I")
            found = value(stream, kind)
            if key == "general.architecture":
                architecture = found
            elif key.endswith(".context_length"):
                lengths[key] = found
            if architecture is not None and f"{architecture}.context_length" in lengths:
                length = lengths[f"{architecture}.context_length"]
                if type(length) is not int or length < 1:
                    raise ValueError(f"{path}: {architecture}.context_length is not a positive count")
                return length
    raise ValueError(f"{path} names no context length for its architecture")
