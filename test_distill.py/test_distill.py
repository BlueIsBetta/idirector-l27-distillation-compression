"""Tests for distillation compression. Run: python3 test_distill.py"""
from compress import compress_model, compression_ratio, decompress_model
from distill import distill_pipeline, evaluate, make_dataset, split_dataset
from student import Student
from teacher import Teacher


def test_soft_labels_sum_to_one():
    teacher = Teacher(hidden=8, seed=1)
    soft = teacher.soft_labels([0.5, -0.5], temperature=2.0)
    assert len(soft) == 2
    assert abs(sum(soft) - 1.0) < 1e-9
    assert all(0.0 < p < 1.0 for p in soft)
    print("PASS test_soft_labels_sum_to_one")


def test_student_smaller_than_teacher():
    teacher = Teacher(hidden=8, seed=1)
    student = Student(hidden=2, seed=2)
    assert student.parameter_count() < teacher.parameter_count()
    assert student.size_bytes() < teacher.size_bytes()
    print("PASS test_student_smaller_than_teacher")


def test_distill_improves_student():
    result = distill_pipeline()
    assert result["student_accuracy"] >= result["student_before"]
    assert result["student_accuracy"] >= 0.8
    assert result["quality_retention"] >= 0.8
    print("PASS test_distill_improves_student")


def test_no_leakage():
    data = make_dataset()
    train, heldout = split_dataset(data)
    train_ids = {id(x) for x, _ in train}
    heldout_ids = {id(x) for x, _ in heldout}
    assert train_ids.isdisjoint(heldout_ids)
    assert len(train) + len(heldout) == len(data)
    print("PASS test_no_leakage")


def test_rollback_exact():
    student = Student(hidden=2, seed=2)
    snap = student.snapshot()
    student.w1[0][0] += 1.0
    student.b2[0] += 1.0
    student.restore(snap)
    assert student.w1 == snap["w1"]
    assert student.b1 == snap["b1"]
    assert student.w2 == snap["w2"]
    assert student.b2 == snap["b2"]
    print("PASS test_rollback_exact")


def test_compress():
    student = Student(hidden=2, seed=2)
    packed = compress_model(student)
    loaded = decompress_model(packed)
    assert packed["compressed_bytes"] < packed["original_bytes"]
    assert compression_ratio(student) > 1.0
    for row, loaded_row in zip(student.w1, loaded.w1):
        for value, loaded_value in zip(row, loaded_row):
            assert abs(value - loaded_value) < 0.05
    for row, loaded_row in zip(student.w2, loaded.w2):
        for value, loaded_value in zip(row, loaded_row):
            assert abs(value - loaded_value) < 0.05
    assert loaded.b1 == student.b1
    assert loaded.b2 == student.b2
    print("PASS test_compress")


if __name__ == "__main__":
    test_soft_labels_sum_to_one()
    test_student_smaller_than_teacher()
    test_distill_improves_student()
    test_no_leakage()
    test_rollback_exact()
    test_compress()
    print("ALL TESTS RAN CLEAN")
