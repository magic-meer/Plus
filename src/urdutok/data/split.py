import random
from collections.abc import Iterable
from typing import Literal

from urdutok.data.types import Doc

Split = Literal["train", "valid", "test"]


def _ngrams(text: str, n: int) -> set[str]:
    return {text[i : i + n] for i in range(len(text) - n + 1)}


def make_splits(
    docs: Iterable[Doc],
    ratios: tuple[float, float, float] = (0.98, 0.01, 0.01),
    seed: int = 42,
) -> dict[Split, list[Doc]]:
    pool = list(docs)
    ids = [doc.id for doc in pool]
    random.Random(seed).shuffle(ids)
    by_id = {doc.id: doc for doc in pool}
    n_train = int(len(ids) * ratios[0])
    n_valid = int(len(ids) * ratios[1])
    return {
        "train": [by_id[i] for i in ids[:n_train]],
        "valid": [by_id[i] for i in ids[n_train : n_train + n_valid]],
        "test": [by_id[i] for i in ids[n_train + n_valid :]],
    }


def contamination_report(
    train: list[Doc], test: list[Doc], n_gram: int = 13
) -> dict[str, int]:
    train_grams = {gram for doc in train for gram in _ngrams(doc.text, n_gram)}
    shared: set[str] = set()
    contaminated = 0
    for doc in test:
        overlap = _ngrams(doc.text, n_gram) & train_grams
        if overlap:
            contaminated += 1
            shared |= overlap
    return {"shared_ngrams": len(shared), "contaminated_test_docs": contaminated}
