import json
from pathlib import Path

import pytest
from tokenizers import Tokenizer, models, pre_tokenizers

from urdutok.experiment import (
    RunSpec,
    bytes_per_token,
    derive_steps_for_bytes,
    expand_grid,
    validate_metrics,
)


def test_expand_grid_dedups_and_counts():
    cfg = {"tokenizers": ["ur-bpe-32k", "multi-bpe-32k"],
           "models": ["proxy-30m"], "budgets": ["equal_bytes"], "seeds": [0, 1]}
    specs = expand_grid(cfg)
    assert len(specs) == 4
    assert len({s.run_id for s in specs}) == 4
    assert all(isinstance(s, RunSpec) for s in specs)
    assert specs[0].run_id == "ur-bpe-32k__proxy-30m__equal_bytes__s0"


def test_validate_metrics_rejects_bad_values(tmp_path):
    d = {"run_id": "x", "tokenizer": "ur-bpe-32k", "tokenizer_sha": "ab",
         "model": "proxy-30m", "model_params_nonemb": 1, "model_params_total": 2,
         "seed": 0, "budget": "equal_bytes", "tokens_seen": 10, "bytes_seen": 20,
         "target_bytes": 20, "flops": 1, "val_bpb": float("nan"), "val_bpb_by_domain": {},
         "train_loss_first": 1.0, "train_loss_last": 0.5, "wall_time_s": 1.0,
         "gpu": "T4", "git_sha": "0" * 40, "config_hash": "cd", "status": "ok"}
    with pytest.raises(ValueError, match="val_bpb"):
        validate_metrics(d)


def test_run_rejects_unknown_budget():
    from urdutok.experiment import run

    with pytest.raises(ValueError, match="budget"):
        run(RunSpec("ur-bpe-32k", "proxy-30m", "equal_chars", 0), {})


def test_derive_steps_for_bytes_rejects_non_positive():
    for args in [(0, 2.0, 16), (100, 0.0, 16), (100, 2.0, 0), (-1, 2.0, 16)]:
        with pytest.raises(ValueError):
            derive_steps_for_bytes(*args)


def _byte_tokenizer(path: Path) -> Path:
    alphabet = pre_tokenizers.ByteLevel.alphabet()
    tok = Tokenizer(models.BPE(vocab={char: i for i, char in enumerate(alphabet)}, merges=[]))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    path.mkdir(parents=True)
    tok.save(str(path / "tokenizer.json"))
    return path


def _word_tokenizer(path: Path, text: str) -> Path:
    words = sorted(set(text.split()))
    vocab = {word: i for i, word in enumerate(words)}
    vocab["[UNK]"] = len(words)
    tok = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    path.mkdir(parents=True)
    tok.save(str(path / "tokenizer.json"))
    return path


def test_equal_bytes_budget_equalizes_bytes_not_tokens(tmp_path):
    text = "\n".join(["اردو زبان ہے", "اردو متن"] * 20)
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text(
        "\n".join(json.dumps({"id": str(i), "text": line}) for i, line in enumerate(text.splitlines())),
        encoding="utf-8",
    )
    high_fertility = _byte_tokenizer(tmp_path / "high")
    low_fertility = _word_tokenizer(tmp_path / "low", text)
    bpt_high = bytes_per_token(high_fertility, corpus)
    bpt_low = bytes_per_token(low_fertility, corpus)
    assert bpt_high < bpt_low

    target_bytes, batch_tokens = 10_000, 256
    steps_high = derive_steps_for_bytes(target_bytes, bpt_high, batch_tokens)
    steps_low = derive_steps_for_bytes(target_bytes, bpt_low, batch_tokens)
    bytes_high = steps_high * batch_tokens * bpt_high
    bytes_low = steps_low * batch_tokens * bpt_low
    tokens_high = steps_high * batch_tokens
    tokens_low = steps_low * batch_tokens

    assert bytes_high == pytest.approx(bytes_low, rel=0.01)
    assert tokens_high > tokens_low
