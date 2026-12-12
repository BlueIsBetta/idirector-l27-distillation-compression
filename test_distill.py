"""L27 tests: distillation/compression with held-out quality retention,
no leakage, latency and size improvement, exact rollback."""
from compress import weights_hash
from distill import (compress_student, contamination_check, distill_student,
                     evaluate, make_dataset, train_teacher)
from teacher import TeacherModel


def check(name, condition):
    print(("PASS " if condition else "FAIL ") + name)
    assert condition, name


def main():
    train, heldout = make_dataset()
    check("heldout leakage check clean disjoint splits",
          contamination_check(train, heldout) is True
          and not ({r["id"] for r in train} & {r["id"] for r in heldout}))
    leaked = heldout + [train[0]]
    try:
        contamination_check(train, leaked)
        refused = False
    except ValueError:
        refused = True
    check("heldout leakage refused when contaminated", refused)

    teacher = TeacherModel()
    train_teacher(teacher, train)
    soft = teacher.soft_labels([r["x"] for r in train[:8]], temperature=2.0)
    check("temperature soft labels sum to one",
          all(abs(sum(row) - 1.0) < 1e-9 for row in soft))

    student, loss = distill_student(teacher, train)
    check("student smaller params than teacher",
          student.param_count() < teacher.param_count() / 3)
    metrics = evaluate(teacher, student, heldout)
    check("teacher heldout accuracy strong",
          metrics["teacher_heldout_accuracy"] >= 0.85)
    check("student heldout quality retention",
          metrics["quality_retention"] >= 0.9
          and metrics["student_heldout_accuracy"] >= 0.8)
    check("latency ops improvement student faster",
          metrics["latency_ops_ratio"] <= 0.35
          and student.ops_per_inference() < teacher.ops_per_inference())

    student2, _loss2 = distill_student(teacher, train)
    check("deterministic distillation repeat hash",
          weights_hash(student.weights()) == weights_hash(student2.weights()))

    pre_hash = weights_hash(student.weights())
    snapshot, evidence = compress_student(student)
    check("compression int8 size reduction", evidence["size_ratio"] <= 0.45)
    check("pruning sparsity measured", evidence["sparsity"] >= 0.25)
    xs = [r["x"] for r in heldout]
    ys = [r["y"] for r in heldout]
    check("compressed student quality retained",
          student.accuracy(xs, ys) >= metrics["student_heldout_accuracy"] - 0.1)
    restored = snapshot.rollback(student)
    check("exact rollback hash restored",
          restored == pre_hash == weights_hash(student.weights()))
print("ALL TESTS RAN CLEAN")


if __name__ == "__main__":
    main()
