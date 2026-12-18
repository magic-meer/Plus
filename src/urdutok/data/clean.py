import unicodedata
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Literal

from urdutok.data.types import Doc

_YEH_KAF = str.maketrans({"\u0643": "\u06a9", "\u064a": "\u06cc", "\u0649": "\u06cc"})

_DIACRITICS = str.maketrans(
    {
        chr(cp): None
        for start, end in (
            (0x0610, 0x061A),
            (0x064B, 0x065F),
            (0x0670, 0x0670),
            (0x06D6, 0x06ED),
        )
        for cp in range(start, end + 1)
    }
)


@dataclass
class NormalizePolicy:
    fold_presentation_forms: bool = True
    unify_yeh_kaf: bool = True
    strip_diacritics: bool = True
    zwnj: Literal["keep", "space", "drop"] = "space"


_DEFAULT_POLICY = NormalizePolicy()


def normalize_urdu(text: str, policy: NormalizePolicy = _DEFAULT_POLICY) -> str:
    if policy.fold_presentation_forms:
        text = unicodedata.normalize("NFKC", text)
    if policy.unify_yeh_kaf:
        text = text.translate(_YEH_KAF)
    if policy.strip_diacritics:
        text = text.translate(_DIACRITICS)
    if policy.zwnj == "space":
        text = text.replace("\u200c", " ")
    elif policy.zwnj == "drop":
        text = text.replace("\u200c", "")
    return " ".join(text.split())


def is_urdu_doc(text: str, min_urdu_ratio: float = 0.6) -> bool:
    chars = [ch for ch in text if not ch.isspace()]
    if not chars:
        return False
    urdu = sum(1 for ch in chars if "\u0600" <= ch <= "\u06ff")
    return urdu / len(chars) >= min_urdu_ratio


def clean_docs(docs: Iterable[Doc], policy: NormalizePolicy) -> Iterator[Doc]:
    for doc in docs:
        text = normalize_urdu(doc.text, policy)
        if is_urdu_doc(text):
            yield Doc(doc.id, text, doc.source)
