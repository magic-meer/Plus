from urdutok.data.split import contamination_report, make_splits
from urdutok.data.types import Doc


def test_splits_are_disjoint_and_deterministic():
    docs = [Doc(str(i), f"متن {i} " * 20, "w") for i in range(1000)]
    a = make_splits(docs, seed=42)
    b = make_splits(docs, seed=42)
    ids = {k: {d.id for d in v} for k, v in a.items()}
    assert ids["train"] & ids["test"] == set()
    assert [d.id for d in a["train"]] == [d.id for d in b["train"]]
    assert len(a["train"]) + len(a["valid"]) + len(a["test"]) == 1000


def test_contamination_found():
    shared = "یہ ایک مشترکہ پیراگراف ہے جو دونوں میں موجود ہے" * 3
    train = [Doc("t", shared, "w")]
    test = [Doc("s", shared, "w")]
    rep = contamination_report(train, test, n_gram=13)
    assert rep["contaminated_test_docs"] == 1
