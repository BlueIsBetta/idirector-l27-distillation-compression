"""Int8 quantization compression for the student model."""
from student import Student


def quantize(values):
    max_abs = max((abs(v) for v in values), default=0.0)
    scale = max_abs / 127.0 if max_abs else 1.0
    ints = [max(-127, min(127, round(v / scale))) for v in values]
    return ints, scale


def dequantize(ints, scale):
    return [i * scale for i in ints]


def _flatten(matrix):
    return [v for row in matrix for v in row]


def compress_model(student):
    flat = _flatten(student.w1) + _flatten(student.w2)
    ints, scale = quantize(flat)
    biases = list(student.b1) + list(student.b2)
    return {
        "hidden": student.hidden,
        "scale": scale,
        "weights_int8": ints,
        "biases": biases,
        "original_bytes": student.size_bytes(),
        "compressed_bytes": len(ints) + len(biases) * 8 + 16,
    }


def decompress_model(packed):
    hidden = packed["hidden"]
    flat = dequantize(packed["weights_int8"], packed["scale"])
    model = Student(hidden=hidden)
    w1_size = 2 * hidden
    w1_flat = flat[:w1_size]
    w2_flat = flat[w1_size:w1_size + hidden * 2]
    model.w1 = [w1_flat[i * hidden:(i + 1) * hidden] for i in range(2)]
    model.w2 = [w2_flat[i * 2:(i + 1) * 2] for i in range(hidden)]
    model.b1 = list(packed["biases"][:hidden])
    model.b2 = list(packed["biases"][hidden:hidden + 2])
    return model


def compression_ratio(student):
    packed = compress_model(student)
    if not packed["compressed_bytes"]:
        return 0.0
    return packed["original_bytes"] / packed["compressed_bytes"]
