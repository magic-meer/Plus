import hashlib
import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from tokenizers import Tokenizer, models, pre_tokenizers, trainers

from urdutok.model.train import ModelConfig, non_embedding_params, train

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "tiny_corpus.txt"


def _tiny_tokenizer(text: str, path: Path) -> Path:
    tok = Tokenizer(models.BPE(unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    trainer = trainers.BpeTrainer(
        vocab_size=256,
        min_frequency=1,
        special_tokens=["[UNK]", "[BOS]", "[EOS]", "[PAD]"],
        show_progress=False,
    )
    tok.train_from_iterator(text.splitlines(), trainer=trainer)
    path.parent.mkdir(parents=True, exist_ok=True)
    tok.save(str(path))
    return path


def _corpus_jsonl(text: str, path: Path, docs: int) -> Path:
    with path.open("w", encoding="utf-8") as f:
        for i in range(docs):
            f.write(json.dumps({"id": str(i), "text": text, "source": "fixture"}, ensure_ascii=False) + "\n")
    return path


@pytest.mark.slow
def test_smoke_train_loss_decreases(tmp_path):
    base = FIXTURE.read_text(encoding="utf-8")
    reps = max(1, 200_000 // len(base.encode("utf-8")) + 1)
    tok = _tiny_tokenizer(base * reps, tmp_path / "tok" / "tokenizer.json")
    corpus_jsonl = _corpus_jsonl(base, tmp_path / "corpus.jsonl", docs=reps)
    cfg = ModelConfig(depth=4, width=64, heads=4, kv_heads=2, context=64,
                      lr=3e-3, warmup=2, max_steps=20, batch_tokens=512,
                      budget="equal_bytes", seed=0)
    r = train(cfg, tok, corpus_jsonl, corpus_jsonl, tmp_path / "run")
    assert r.final_val_bpb < r.initial_val_bpb
    assert r.checkpoint.exists()
    assert (tmp_path / "run" / "train_diagnostics.json").exists()
    assert (tmp_path / "run" / "tokenizer.json").read_bytes() == tok.read_bytes()
    assert r.tokenizer_sha == hashlib.sha256(tok.read_bytes()).hexdigest()
    assert set(r.val_bpb_by_domain) == {"fixture"}
    assert r.val_bpb_by_domain["fixture"] == pytest.approx(r.final_val_bpb)
    assert not (tmp_path / "run" / "ckpt.pt.tmp").exists()


@pytest.mark.slow
def test_corrupt_checkpoint_starts_over(tmp_path, capsys):
    base = FIXTURE.read_text(encoding="utf-8")
    reps = max(1, 200_000 // len(base.encode("utf-8")) + 1)
    tok = _tiny_tokenizer(base * reps, tmp_path / "tok" / "tokenizer.json")
    corpus_jsonl = _corpus_jsonl(base, tmp_path / "corpus.jsonl", docs=reps)
    cfg = ModelConfig(depth=2, width=32, heads=2, kv_heads=1, context=16,
                      lr=1e-3, warmup=1, max_steps=5, batch_tokens=64, seed=0)
    run_dir = tmp_path / "run"
    train(cfg, tok, corpus_jsonl, corpus_jsonl, run_dir)
    (run_dir / "ckpt.pt").write_bytes(b"not a checkpoint")
    result = train(cfg, tok, corpus_jsonl, corpus_jsonl, run_dir)
    assert result.checkpoint.exists()
    assert (run_dir / "ckpt.pt").read_bytes() != b"not a checkpoint"
    assert "starting over" in capsys.readouterr().out


def test_non_embedding_params_formula():
    cfg = ModelConfig(depth=2, width=64, heads=4, kv_heads=2)
    per_layer = 2 * 64**2 + 2 * 64 * 32 + 3 * 64 * 170 + 2 * 64
    assert non_embedding_params(cfg) == 2 * per_layer + 64


def test_initial_loss_near_ln_vocab():
    import math

    from urdutok.model.train import TinyLlama, _lm_loss, _rope_cache

    cfg = ModelConfig(depth=2, width=64, heads=4, kv_heads=2, context=16)
    vocab = 256
    model = TinyLlama(cfg, vocab)
    cos, sin = _rope_cache(cfg.context, cfg.width // cfg.heads, torch.device("cpu"))
    x = torch.randint(0, vocab, (2, 8))
    y = torch.randint(0, vocab, (2, 8))
    loss, _ = _lm_loss(model, x, y, cos, sin)
    assert abs(loss.item() - math.log(vocab)) < 1.0
