"""Distillation compression pipeline: teacher soft labels, smaller student, int8 compression."""
import json
import random
import time

from compress import compress_model, compression_ratio, decompress_model
from student import Student
from teacher import Teacher


def make_dataset(n=120, seed=7):
    rng = random.Random(seed)
    data = []
    for i in range(n):
        label = i % 2
        center = 0.8 if label else -0.8
        x = [rng.gauss(center, 0.35), rng.gauss(center, 0.35)]
        data.append((x, label))
    rng.shuffle(data)
    return data


def split_dataset(data):
    train = data[:80]
    heldout = data[80:]
    return train, heldout


def evaluate(model, data):
    if not data:
        return 0.0
    correct = sum(1 for x, y in data if model.predict(x) == y)
    return correct / len(data)


def latency_ms(model, data, repeats=20):
    if not data:
        return 0.0
    start = time.perf_counter()
    for _ in range(repeats):
        for x, _ in data:
            model.predict(x)
    elapsed = time.perf_counter() - start
    return elapsed * 1000.0 / (repeats * len(data))


def train_student(student, train_data, teacher=None, epochs=80, lr=0.1, temperature=2.0, alpha=0.7):
    if teacher is None:
        student.train(train_data, epochs=epochs, lr=lr)
    else:
        student.train_distilled(
            train_data,
            teacher,
            epochs=epochs,
            lr=lr,
            temperature=temperature,
            alpha=alpha,
        )
    return student


def distill_pipeline():
    data = make_dataset()
    train, heldout = split_dataset(data)
    teacher = Teacher(hidden=8, seed=1)
    teacher.train(train)
    student = Student(hidden=2, seed=2)
    student_before = evaluate(student, heldout)
    train_student(student, train, teacher=teacher)
    teacher_accuracy = evaluate(teacher, heldout)
    student_accuracy = evaluate(student, heldout)
    packed = compress_model(student)
    restored = decompress_model(packed)
    restored_accuracy = evaluate(restored, heldout)
    return {
        "train_size": len(train),
        "heldout_size": len(heldout),
        "teacher_accuracy": teacher_accuracy,
        "student_before": student_before,
        "student_accuracy": student_accuracy,
        "restored_accuracy": restored_accuracy,
        "quality_retention": student_accuracy / teacher_accuracy if teacher_accuracy else 0.0,
        "teacher_bytes": teacher.size_bytes(),
        "student_bytes": student.size_bytes(),
        "compressed_bytes": packed["compressed_bytes"],
        "compression_ratio": compression_ratio(student),
        "teacher_latency_ms": latency_ms(teacher, heldout),
        "student_latency_ms": latency_ms(student, heldout),
    }


def main():
    result = distill_pipeline()
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
