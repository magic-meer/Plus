from urdutok.data.dedup import dedup_documents
from urdutok.data.types import Doc


def test_exact_duplicates_removed():
    docs = [Doc("1", "یہ متن ہے", "a"), Doc("2", "یہ متن ہے", "b"), Doc("3", "دوسرا متن", "c")]
    assert [d.id for d in dedup_documents(docs)] == ["1", "3"]


def test_near_duplicate_removed_at_threshold():
    base = "اردو طویل متن " * 40
    near = base + "ایک نیا جملہ"
    docs = [Doc("1", base, "a"), Doc("2", near, "b")]
    assert [d.id for d in dedup_documents(docs, threshold=0.85)] == ["1"]
