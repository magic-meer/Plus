import importlib
import json
import math
from dataclasses import asdict

import pytest

torch = pytest.importorskip("torch")

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from urdutok.eval.generation import rate
from urdutok.eval.sentiment import finetune
from urdutok.model.train import ModelConfig, TinyLlama

VOCAB = {
    "[UNK]": 0,
    "خوش": 1,
    "اداس": 2,
    "میں": 3,
    "ہوں": 4,
    "ہے": 5,
    "نہیں": 6,
    "بہت": 7,
    "اچھا": 8,
    "برا": 9,
    "کیا": 10,
    "آپ": 11,
}
CONFIG = ModelConfig(depth=1, width=16, heads=2, kv_heads=1, context=16, max_steps=1)


def _tiny_checkpoint(tmp_path):
    tokenizer = Tokenizer(WordLevel(VOCAB, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.save(str(tmp_path / "tokenizer.json"))
    model = TinyLlama(CONFIG, len(VOCAB))
    checkpoint = tmp_path / "ckpt.pt"
    torch.save(
        {
            "step": 0,
            "config": json.dumps(asdict(CONFIG), sort_keys=True),
            "model": model.state_dict(),
            "optim": {},
        },
        checkpoint,
    )
    return checkpoint


def _sentiment_csv(tmp_path):
    lines = ["text,label"]
    for i in range(20):
        text = "میں خوش ہوں" if i % 2 == 0 else "میں اداس ہوں"
        lines.append(f"{text},{'positive' if i % 2 == 0 else 'negative'}")
    path = tmp_path / "sentiment.csv"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


@pytest.mark.slow
def test_finetune_returns_accuracy(tmp_path):
    accuracy = finetune(_tiny_checkpoint(tmp_path), _sentiment_csv(tmp_path), seed=0)
    assert 0.0 <= accuracy <= 1.0


@pytest.mark.slow
@pytest.mark.parametrize("module_name", ["generation", "sentiment"])
def test_tokenizer_resolves_from_run_dir_not_metrics(tmp_path, module_name):
    module = importlib.import_module(f"urdutok.eval.{module_name}")
    checkpoint = _tiny_checkpoint(tmp_path)
    (tmp_path / "metrics.json").write_text(json.dumps({"tokenizer": "arm-name"}), encoding="utf-8")
    assert module._load_tokenizer(checkpoint) is not None
    (tmp_path / "tokenizer.json").unlink()
    with pytest.raises(FileNotFoundError, match="tokenizer.json"):
        module._load_tokenizer(checkpoint)


def test_rate_averages_raters_per_prompt(tmp_path):
    scores = rate(
        _tiny_checkpoint(tmp_path),
        ["میں خوش ہوں", "میں اداس ہوں"],
        [lambda text: 1, lambda text: 0],
    )
    assert set(scores) == {"prompt_0", "prompt_1", "mean"}
    assert all(math.isfinite(value) for value in scores.values())
    assert all(value == 0.5 for value in scores.values())
