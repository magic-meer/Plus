from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import torch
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


@torch.no_grad()
def _generate(
    model: TinyLlama,
    tokenizer: Tokenizer,
    prompt: str,
    cfg: ModelConfig,
    cos: torch.Tensor,
    sin: torch.Tensor,
    max_new_tokens: int = 32,
) -> str:
    model.eval()
    ids = tokenizer.encode(prompt).ids or [0]
    for _ in range(max_new_tokens):
        window = torch.tensor([ids[-cfg.context :]])
        hidden = model(window, cos[: window.size(1)], sin[: window.size(1)])
        ids.append(int(model.lm_head(hidden[:, -1]).argmax(-1)))
    return tokenizer.decode(ids)


def rate(
    checkpoint: Path,
    prompts: list[str],
    raters: list[Callable[[str], int]],
) -> dict[str, float]:
    if not raters:
        raise ValueError("at least one rater is required")
    model, cfg, tokenizer = _load_checkpoint(checkpoint)
    cos, sin = _rope_cache(cfg.context, cfg.width // cfg.heads, torch.device("cpu"))
    scores: dict[str, float] = {}
    for i, prompt in enumerate(prompts):
        text = _generate(model, tokenizer, prompt, cfg, cos, sin)
        per_rater = [float(rater(text)) for rater in raters]
        scores[f"prompt_{i}"] = sum(per_rater) / len(per_rater)
    scores["mean"] = sum(scores.values()) / len(prompts) if prompts else 0.0
    return scores
