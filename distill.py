"""Distillation + compression pipeline (L27).

A large teacher is trained on the train split only. A student with a
fraction of the parameters is distilled from the teacher's soft labels
on that same train split. Held-out data is never trained on: splits
are disjoint by sample id and a contamination check refuses overlap.
Quality is measured on held-out data, latency by multiply-accumulates
per inference (plus a measured wall-clock check in the demo), size by
int8-quantized bytes, and rollback restores the exact pre-compression
weights hash.
"""
import random
import time

from compress import (RollbackSnapshot, compressed_size_bytes,
                      dequantize_int8, float_size_bytes, prune,
                      quantize_int8, weights_hash)
from student import StudentModel
from teacher import TeacherModel

CONFIG = {"title": "Distillation Compression Ladder L27", "input_dim": 12,
          "num_classes": 4, "teacher_hidden": 24, "student_hidden": 4,
          "temperature": 2.0, "train_size": 320, "heldout_size": 160}


def make_dataset(seed=2703, train_size=320, heldout_size=160,
                 input_dim=12, num_classes=4):
    """Deterministic synthetic classification data with disjoint split ids."""
    rng = random.Random(seed)
    prototypes = [[rng.gauss(0, 1.4) for _ in range(input_dim)]
                  for _ in range(num_classes)]

    def sample(sample_id):
        label = sample_id % num_classes
        x = [prototypes[label][i] + rng.gauss(0, 0.55) for i in range(input_dim)]
        return {"id": sample_id, "x": x, "y": label}

    train = [sample(i) for i in range(train_size)]
    heldout = [sample(train_size + i) for i in range(heldout_size)]
    return train, heldout


def contamination_check(train, heldout):
    """Refuse any held-out sample id appearing in training (leakage)."""
    train_ids = {row["id"] for row in train}
    leaked = [row["id"] for row in heldout if row["id"] in train_ids]
    if leaked:
        raise ValueError("held-out leakage: ids %s in train split" % leaked[:5])
    return True


def train_teacher(teacher, train, epochs=120, lr=0.5):
    xs = [row["x"] for row in train]
    ys = [row["y"] for row in train]
    onehot = [[1.0 if c == y else 0.0 for c in range(teacher.num_classes)]
              for y in ys]
    # Same full-batch trainer, hard labels only (alpha_soft=0).
    return StudentModel.train_distill(teacher, xs, ys, onehot,
                                      temperature=1.0, alpha_soft=0.0,
                                      epochs=epochs, lr=lr)


def distill_student(teacher, train, temperature=2.0, epochs=180, lr=0.5):
    xs = [row["x"] for row in train]
    ys = [row["y"] for row in train]
    soft = teacher.soft_labels(xs, temperature)
    student = StudentModel(teacher.input_dim, CONFIG["student_hidden"],
                           teacher.num_classes)
    loss = student.train_distill(xs, ys, soft, temperature=temperature,
                                 epochs=epochs, lr=lr)
    return student, loss


def evaluate(teacher, student, heldout):
    xs = [row["x"] for row in heldout]
    ys = [row["y"] for row in heldout]
    teacher_acc = teacher.accuracy(xs, ys)
    student_acc = student.accuracy(xs, ys)
    retention = student_acc / teacher_acc if teacher_acc else 0.0
    return {"teacher_heldout_accuracy": teacher_acc,
            "student_heldout_accuracy": student_acc,
            "quality_retention": retention,
            "teacher_params": teacher.param_count(),
            "student_params": student.param_count(),
            "param_ratio": student.param_count() / teacher.param_count(),
            "teacher_ops": teacher.ops_per_inference(),
            "student_ops": student.ops_per_inference(),
            "latency_ops_ratio": student.ops_per_inference()
            / teacher.ops_per_inference()}


def compress_student(student, prune_fraction=0.3):
    """Prune + int8-quantize the student in place. Returns the snapshot
    of exact pre-compression weights plus size/sparsity evidence."""
    snapshot = RollbackSnapshot(student.weights())
    weights = student.weights()
    pruned_w1, sparsity1 = prune(weights["w1"], prune_fraction)
    pruned_w2, sparsity2 = prune(weights["w2"], prune_fraction)
    q1, scale1 = quantize_int8(pruned_w1)
    q2, scale2 = quantize_int8(pruned_w2)
    student.set_weights({"w1": dequantize_int8(q1, scale1), "b1": weights["b1"],
                         "w2": dequantize_int8(q2, scale2), "b2": weights["b2"]})
    evidence = {"sparsity": (sparsity1 + sparsity2) / 2.0,
                "float_bytes": float_size_bytes(weights),
                "compressed_bytes": compressed_size_bytes(weights),
                "pre_compression_hash": snapshot.hash}
    evidence["size_ratio"] = evidence["compressed_bytes"] / evidence["float_bytes"]
    return snapshot, evidence


def run_pipeline():
    train, heldout = make_dataset(train_size=CONFIG["train_size"],
                                  heldout_size=CONFIG["heldout_size"])
    contamination_check(train, heldout)
    teacher = TeacherModel(CONFIG["input_dim"], CONFIG["teacher_hidden"],
                           CONFIG["num_classes"])
    train_teacher(teacher, train)
    student, loss = distill_student(teacher, train, CONFIG["temperature"])
    metrics = evaluate(teacher, student, heldout)
    metrics["distill_loss"] = loss
    snapshot, evidence = compress_student(student)
    metrics.update(evidence)
    xs = [row["x"] for row in heldout]
    ys = [row["y"] for row in heldout]
    metrics["compressed_heldout_accuracy"] = student.accuracy(xs, ys)
    metrics["rollback_hash"] = snapshot.rollback(student)
    metrics["student_hash_after_rollback"] = weights_hash(student.weights())
    return metrics


def _demo():
    start = time.perf_counter()
    metrics = run_pipeline()
    elapsed = time.perf_counter() - start
    for key in sorted(metrics):
        print(key, metrics[key])
    print("pipeline_seconds %.3f" % elapsed)


if __name__ == "__main__":
    _demo()
