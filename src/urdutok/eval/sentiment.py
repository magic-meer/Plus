from __future__ import annotations

import json
import random
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from urdutok.model.train import ModelConfig, TinyLlama, _rope_cache


def _load_checkpoint(checkpoint: Path) -> tuple[TinyLlama, ModelConfig, Tokenizer]:
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    cfg = ModelConfig(**json.loads(payload["config"]))
    model = TinyLlama(cfg, payload["model"]["tok_emb.weight"].shape[0])
    model.load_state_dict(payload["model"])
    return model, cfg, _load_tokenizer(checkpoint)


def _load_tokenizer(checkpoint: Path) -> Tokenizer:
    run_dir = checkpoint.parent
    candidates = [run_dir / "tokenizer.json"]
    metrics = run_dir / "metrics.json"
    if metrics.exists():
        recorded = Path(json.loads(metrics.read_text(encoding="utf-8"))["tokenizer"])
        candidates.insert(0, recorded / "tokenizer.json" if recorded.is_dir() else recorded)
    for candidate in candidates:
        if candidate.exists():
            return Tokenizer.from_file(str(candidate))
    raise FileNotFoundError(f"no tokenizer found beside {checkpoint}")


def _encode(texts: list[str], tokenizer: Tokenizer, context: int) -> tuple[torch.Tensor, torch.Tensor]:
    rows = [(tokenizer.encode(text).ids or [0])[:context] for text in texts]
    ids = torch.zeros(len(rows), max(len(row) for row in rows), dtype=torch.long)
    mask = torch.zeros_like(ids)
    for i, row in enumerate(rows):
        ids[i, : len(row)] = torch.tensor(row)
        mask[i, : len(row)] = 1
    return ids, mask


def _split(n: int, seed: int) -> tuple[list[int], list[int], list[int]]:
    if n < 10:
        raise ValueError("need at least 10 examples for an 80/10/10 split")
    order = list(range(n))
    random.Random(seed).shuffle(order)
    n_train = int(0.8 * n)
    n_val = int(0.1 * n)
    return order[:n_train], order[n_train : n_train + n_val], order[n_train + n_val :]


def _pool(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weights = mask.unsqueeze(-1)
    return (hidden * weights).sum(1) / weights.sum(1).clamp(min=1)


@torch.no_grad()
def _accuracy(
    model: TinyLlama,
    head: torch.nn.Linear,
    ids: torch.Tensor,
    mask: torch.Tensor,
    targets: torch.Tensor,
    indices: list[int],
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> float:
    model.eval()
    head.eval()
    if not indices:
        return 0.0
    batch = torch.tensor(indices)
    x = ids[batch]
    logits = head(_pool(model(x, cos[: x.size(1)], sin[: x.size(1)]), mask[batch]))
    return (logits.argmax(-1) == targets[batch]).float().mean().item()


def finetune(checkpoint: Path, data_csv: Path, seed: int) -> float:
    torch.manual_seed(seed)
    model, cfg, tokenizer = _load_checkpoint(checkpoint)
    frame = pd.read_csv(data_csv)
    if frame.empty:
        raise ValueError("data_csv is empty")
    if not {"text", "label"} <= set(frame.columns):
        raise ValueError("data_csv must have text and label columns")
    labels = sorted(frame["label"].astype(str).unique())
    label_to_id = {label: i for i, label in enumerate(labels)}
    ids, mask = _encode(frame["text"].astype(str).tolist(), tokenizer, cfg.context)
    targets = torch.tensor([label_to_id[label] for label in frame["label"].astype(str)])
    train_idx, val_idx, test_idx = _split(len(frame), seed)

    head = torch.nn.Linear(cfg.width, len(labels))
    opt = torch.optim.AdamW([*model.parameters(), *head.parameters()], lr=1e-5)
    cos, sin = _rope_cache(cfg.context, cfg.width // cfg.heads, torch.device("cpu"))
    best_val, best_test = -1.0, 0.0
    for _epoch in range(3):
        model.train()
        head.train()
        for start in range(0, len(train_idx), 8):
            batch = train_idx[start : start + 8]
            x = ids[batch]
            logits = head(_pool(model(x, cos[: x.size(1)], sin[: x.size(1)]), mask[batch]))
            loss = F.cross_entropy(logits, targets[batch])
            opt.zero_grad()
            loss.backward()
            opt.step()
        val = _accuracy(model, head, ids, mask, targets, val_idx, cos, sin)
        if val > best_val:
            best_val = val
            best_test = _accuracy(model, head, ids, mask, targets, test_idx, cos, sin)
    return best_test
