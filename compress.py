"""Compression: int8 quantization, magnitude pruning, exact rollback.

Quantized weights store one byte per weight plus a per-matrix scale.
A snapshot captures the exact pre-compression weights and their hash;
rollback restores them bit-for-bit and verifies the hash.
"""
import copy
import hashlib
import json

CONFIG = {"title": "teacher student retention no-leakage compression rollback test", "quant_bits": 8, "prune_fraction": 0.3}


def weights_hash(weights):
    blob = json.dumps(weights, sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()


def quantize_int8(matrix):
    """Return (int8 matrix, scale). Dequantize error <= scale / 2."""
    peak = max((abs(v) for row in matrix for v in row), default=0.0)
    scale = peak / 127.0 if peak > 0 else 1.0
    q = [[max(-127, min(127, round(v / scale))) for v in row] for row in matrix]
    return q, scale


def dequantize_int8(q, scale):
    return [[v * scale for v in row] for row in q]


def prune(matrix, fraction=0.3):
    """Zero the smallest-magnitude `fraction` of weights. Returns (pruned, sparsity)."""
    flat = sorted(abs(v) for row in matrix for v in row)
    if not flat:
        return [row[:] for row in matrix], 0.0
    cutoff_index = min(len(flat) - 1, int(len(flat) * fraction))
    threshold = flat[cutoff_index]
    pruned = [[0.0 if abs(v) <= threshold else v for v in row] for row in matrix]
    zeros = sum(1 for row in pruned for v in row if v == 0.0)
    total = sum(len(row) for row in pruned)
    return pruned, zeros / max(1, total)


def compressed_size_bytes(weights):
    """Bytes if every matrix weight is int8 and biases stay float32."""
    total = 0
    for name, value in weights.items():
        if value and isinstance(value[0], list):
            total += sum(len(row) for row in value) * 1 + 8  # int8 + scale
        else:
            total += len(value) * 4
    return total


def float_size_bytes(weights):
    total = 0
    for value in weights.values():
        if value and isinstance(value[0], list):
            total += sum(len(row) for row in value) * 4
        else:
            total += len(value) * 4
    return total


class RollbackSnapshot:
    """Exact pre-compression state; rollback restores and hash-verifies."""

    def __init__(self, weights):
        self._weights = copy.deepcopy(weights)
        self.hash = weights_hash(self._weights)

    def rollback(self, model):
        model.set_weights(copy.deepcopy(self._weights))
        restored = weights_hash(model.weights())
        if restored != self.hash:
            raise ValueError("rollback hash mismatch: state not restored exactly")
        return restored
