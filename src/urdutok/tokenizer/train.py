from dataclasses import dataclass
from itertools import zip_longest
from pathlib import Path
from typing import Literal

import yaml
from tokenizers import (
    Regex,
    Tokenizer,
    decoders,
    models,
    normalizers,
    pre_tokenizers,
    trainers,
)

from urdutok.data.clean import DIACRITIC_RANGES, NormalizePolicy, normalize_urdu

SPECIAL_TOKENS = ["<pad>", "<s>", "</s>", "<unk>"]

_DIACRITICS_REGEX = "[" + "".join(chr(cp) for start, end in DIACRITIC_RANGES for cp in range(start, end + 1)) + "]"

URDU_PRETOKENIZER = r"[\u0600-\u06ff\u200c]+|[A-Za-z]+|\d+|\s+|[^\s\w]+"

GPT4_PRETOKENIZER = (
    r"'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}"
    r"| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"
)


@dataclass
class TokenizerSpec:
    name: str
    algorithm: Literal["bpe", "unigram", "byte"]
    vocab_size: int
    corpus: Literal["urdu", "multilingual"]
    policy: NormalizePolicy
    pretokenizer: Literal["gpt4", "urdu"] = "urdu"


def _pretokenizer(kind: Literal["gpt4", "urdu"]) -> pre_tokenizers.PreTokenizer:
    pattern = GPT4_PRETOKENIZER if kind == "gpt4" else URDU_PRETOKENIZER
    return pre_tokenizers.Split(Regex(pattern), behavior="isolated")


def _normalizer(policy: NormalizePolicy) -> normalizers.Normalizer:
    steps: list[normalizers.Normalizer] = []
    if policy.fold_presentation_forms:
        steps.append(normalizers.NFKC())
    if policy.unify_yeh_kaf:
        steps.extend(
            [normalizers.Replace("\u0643", "\u06a9"), normalizers.Replace("\u064a", "\u06cc"), normalizers.Replace("\u0649", "\u06cc")]
        )
    if policy.strip_diacritics:
        steps.append(normalizers.Replace(Regex(_DIACRITICS_REGEX), ""))
    if policy.zwnj == "space":
        steps.append(normalizers.Replace("\u200c", " "))
    elif policy.zwnj == "drop":
        steps.append(normalizers.Replace("\u200c", ""))
    steps.append(normalizers.Replace(Regex(r"\s+"), " "))
    return normalizers.Sequence(steps)


def _byte_tokenizer() -> Tokenizer:
    alphabet = pre_tokenizers.ByteLevel.alphabet()
    tok = Tokenizer(
        models.BPE(vocab={ch: i for i, ch in enumerate(alphabet)}, merges=[])
    )
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    return tok


def _trainer(spec: TokenizerSpec) -> trainers.Trainer:
    alphabet = pre_tokenizers.ByteLevel.alphabet()
    if spec.algorithm == "unigram":
        return trainers.UnigramTrainer(
            vocab_size=spec.vocab_size,
            special_tokens=SPECIAL_TOKENS,
            unk_token="<unk>",
            initial_alphabet=alphabet,
            show_progress=False,
        )
    return trainers.BpeTrainer(
        vocab_size=spec.vocab_size,
        special_tokens=SPECIAL_TOKENS,
        min_frequency=1,
        initial_alphabet=alphabet,
        show_progress=False,
    )


def train_tokenizer(spec: TokenizerSpec, corpus_path: Path, out_dir: Path) -> Path:
    if spec.algorithm == "byte":
        tok = _byte_tokenizer()
    else:
        text = normalize_urdu(corpus_path.read_text(encoding="utf-8"), spec.policy)
        model = (
            models.BPE(unk_token=None)
            if spec.algorithm == "bpe"
            else models.Unigram()
        )
        tok = Tokenizer(model)
        tok.normalizer = _normalizer(spec.policy)
        tok.pre_tokenizer = pre_tokenizers.Sequence(
            [_pretokenizer(spec.pretokenizer), pre_tokenizers.ByteLevel(add_prefix_space=False)]
        )
        tok.decoder = decoders.ByteLevel()
        tok.train_from_iterator(text.splitlines(), trainer=_trainer(spec))
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "tokenizer.json"
    tok.save(str(out_path))
    return out_path


def load_specs(config_path: Path) -> list[TokenizerSpec]:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    return [
        TokenizerSpec(
            name=item["name"],
            algorithm=item["algorithm"],
            vocab_size=int(item["vocab_size"]),
            corpus=item["corpus"],
            policy=NormalizePolicy(**item.get("policy", {})),
            pretokenizer=item.get("pretokenizer", "urdu"),
        )
        for item in config["specs"]
    ]


def mix_multilingual(
    urdu_path: Path, extra_paths: dict[str, Path], out_path: Path
) -> Path:
    texts = [
        path.read_text(encoding="utf-8") for path in (urdu_path, *extra_paths.values())
    ]
    budget = min(len(text.encode("utf-8")) for text in texts)
    chunks = [
        text.encode("utf-8")[:budget].decode("utf-8", errors="ignore").splitlines()
        for text in texts
    ]
    lines = [line for row in zip_longest(*chunks) for line in row if line is not None]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path
