import json
import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from tokenizers import Tokenizer


def _encode(tok: Tokenizer, texts: Sequence[str]) -> list[list[int]]:
    return [tok.encode(text, add_special_tokens=False).ids for text in texts]


def _total_tokens(tok: Tokenizer, texts: Sequence[str]) -> int:
    return sum(len(ids) for ids in _encode(tok, texts))


def _total_words(texts: Sequence[str]) -> int:
    return sum(len(text.split()) for text in texts)


def fertility(tok: Tokenizer, texts: Sequence[str]) -> float:
    return _total_tokens(tok, texts) / _total_words(texts)


def bytes_per_token(tok: Tokenizer, texts: Sequence[str]) -> float:
    return sum(len(text.encode("utf-8")) for text in texts) / _total_tokens(tok, texts)


def char_per_token(tok: Tokenizer, texts: Sequence[str]) -> float:
    return sum(len(text) for text in texts) / _total_tokens(tok, texts)


def renyi_efficiency(tok: Tokenizer, texts: Sequence[str], alpha: float = 2.5) -> float:
    counts = Counter(token_id for ids in _encode(tok, texts) for token_id in ids)
    total = sum(counts.values())
    entropy = math.log(sum((count / total) ** alpha for count in counts.values())) / (1 - alpha)
    return entropy / math.log(tok.get_vocab_size())


def _read_lines(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8").splitlines()


def flores_premium(
    tok: Tokenizer,
    flores_dir: Path,
    lang: str = "urd_Arab",
    baseline: str = "eng_Latn",
) -> float:
    lang_lines = _read_lines(flores_dir / f"{lang}.devtest")
    baseline_lines = _read_lines(flores_dir / f"{baseline}.devtest")
    return _total_tokens(tok, lang_lines) / _total_tokens(tok, baseline_lines)


@dataclass
class TokenReport:
    name: str
    vocab_size: int
    fertility: float
    bytes_per_token: float
    chars_per_token: float
    renyi: float
    premium: float

    def to_json(self) -> str:
        return json.dumps(asdict(self))
