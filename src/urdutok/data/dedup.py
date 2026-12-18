import hashlib
from collections import Counter
from collections.abc import Iterable, Iterator

from datasketch import MinHash, MinHashLSH

from urdutok.data.types import Doc

_NGRAM = 9


def _normalize(text: str) -> str:
    return " ".join(text.split())


def _shingles(text: str) -> Iterator[tuple[str, int]]:
    counts = Counter(text[i : i + _NGRAM] for i in range(len(text) - _NGRAM + 1))
    if not counts:
        yield text, 0
        return
    for gram, count in counts.items():
        for occurrence in range(count):
            yield gram, occurrence


def _minhash(text: str, num_perm: int) -> MinHash:
    mh = MinHash(num_perm=num_perm)
    for gram, occurrence in _shingles(text):
        mh.update(f"{gram}\x00{occurrence}".encode())
    return mh


def dedup_documents(
    docs: Iterable[Doc], threshold: float = 0.85, num_perm: int = 64
) -> Iterator[Doc]:
    seen: set[str] = set()
    lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
    for doc in docs:
        text = _normalize(doc.text)
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if digest in seen:
            continue
        mh = _minhash(text, num_perm)
        if lsh.query(mh):
            continue
        seen.add(digest)
        lsh.insert(doc.id, mh)
        yield doc
