from __future__ import annotations

import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from torch import nn

from urdutok.model.bpb import bits_per_byte, bpb_by_source
from urdutok.paths import ROOT

_LOGIT_CHUNK = 128


@dataclass
class ModelConfig:
    depth: int = 6
    width: int = 512
    heads: int = 8
    kv_heads: int = 4
    context: int = 512
    lr: float = 3e-4
    warmup: int = 0
    max_steps: int = 1000
    batch_tokens: int = 8192
    budget: Literal["equal_bytes", "equal_flops"] = "equal_bytes"
    seed: int = 0
    checkpoint_every: int = 0
    eval_every: int = 0


@dataclass
class RunResult:
    final_val_bpb: float
    best_val_bpb: float
    initial_val_bpb: float
    tokens_seen: int
    bytes_seen: int
    flops: float
    checkpoint: Path
    wall_time_s: float
    tokenizer_sha: str = ""
    model_params_nonemb: int = 0
    model_params_total: int = 0
    val_bpb_by_domain: dict[str, float] = field(default_factory=dict)
    train_loss_first: float = 0.0
    train_loss_last: float = 0.0
    gpu: str = ""
    git_sha: str = ""
    config_hash: str = ""


def _mlp_hidden(width: int) -> int:
    return (8 * width) // 3


def non_embedding_params(cfg: ModelConfig) -> int:
    head_dim = cfg.width // cfg.heads
    kv_dim = cfg.kv_heads * head_dim
    per_layer = (
        2 * cfg.width * cfg.width
        + 2 * cfg.width * kv_dim
        + 3 * cfg.width * _mlp_hidden(cfg.width)
        + 2 * cfg.width
    )
    return cfg.depth * per_layer + cfg.width


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        y = x.float()
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.eps)
        return (self.weight * y).to(dtype)


def _rope_cache(seq_len: int, head_dim: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    inv = 1.0 / (10000 ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    freqs = torch.outer(torch.arange(seq_len, device=device).float(), inv)
    return freqs.cos(), freqs.sin()


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    cos, sin = cos.to(x.dtype), sin.to(x.dtype)
    even, odd = x[..., ::2], x[..., 1::2]
    return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.heads = cfg.heads
        self.kv_heads = cfg.kv_heads
        self.head_dim = cfg.width // cfg.heads
        self.q_proj = nn.Linear(cfg.width, cfg.heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.width, cfg.kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.width, cfg.kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.heads * self.head_dim, cfg.width, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        q = self.q_proj(x).view(b, t, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)
        repeat = self.heads // self.kv_heads
        k = k.repeat_interleave(repeat, dim=1)
        v = v.repeat_interleave(repeat, dim=1)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o_proj(y.transpose(1, 2).reshape(b, t, -1))


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.norm1 = RMSNorm(cfg.width)
        self.attn = Attention(cfg)
        self.norm2 = RMSNorm(cfg.width)
        hidden = _mlp_hidden(cfg.width)
        self.gate = nn.Linear(cfg.width, hidden, bias=False)
        self.up = nn.Linear(cfg.width, hidden, bias=False)
        self.down = nn.Linear(hidden, cfg.width, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cos, sin)
        h = self.norm2(x)
        return x + self.down(F.silu(self.gate(h)) * self.up(h))


class TinyLlama(nn.Module):
    def __init__(self, cfg: ModelConfig, vocab_size: int):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, cfg.width)
        nn.init.normal_(self.tok_emb.weight, std=0.02)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.depth))
        self.norm = RMSNorm(cfg.width)
        self.lm_head = nn.Linear(cfg.width, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

    def forward(self, idx: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = self.tok_emb(idx)
        for block in self.blocks:
            x = block(x, cos, sin)
        return self.norm(x)


def _lm_loss(
    model: TinyLlama, x: torch.Tensor, y: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, int]:
    h = model(x, cos, sin)
    total = torch.zeros((), device=x.device)
    for i in range(0, x.size(1), _LOGIT_CHUNK):
        logits = model.lm_head(h[:, i : i + _LOGIT_CHUNK])
        total = total + F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            y[:, i : i + _LOGIT_CHUNK].reshape(-1),
            reduction="sum",
        )
    return total / y.numel(), y.numel()


def _check_cfg(cfg: ModelConfig) -> None:
    if cfg.max_steps < 1:
        raise ValueError("max_steps must be at least 1")
    if cfg.context < 2:
        raise ValueError("context must be at least 2")
    if cfg.heads % cfg.kv_heads:
        raise ValueError("heads must be divisible by kv_heads")
    if cfg.width % cfg.heads:
        raise ValueError("width must be divisible by heads")
    if (cfg.width // cfg.heads) % 2:
        raise ValueError("head dimension must be even for RoPE")


def _load_tokenizer(path: Path) -> tuple[Tokenizer, Path]:
    file = path / "tokenizer.json" if path.is_dir() else path
    return Tokenizer.from_file(str(file)), file


def _load_docs(path: Path) -> list[tuple[str, str]]:
    docs = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            docs.append((row.get("source", "unknown"), row["text"]))
    return docs


def _load_text(path: Path) -> str:
    return "\n".join(text for _, text in _load_docs(path))


def _encode_text(tok: Tokenizer, text: str) -> list[int]:
    ids: list[int] = []
    for line in text.splitlines():
        ids.extend(tok.encode(line).ids)
    return ids


def _batch_stream(
    ids: torch.Tensor, cfg: ModelConfig, gen: torch.Generator, state: dict | None = None
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    seqs = max(1, cfg.batch_tokens // cfg.context)
    n_windows = (len(ids) - 1) // cfg.context
    if n_windows < 1:
        raise ValueError("corpus is shorter than one context window")
    if state and "order" in state:
        order = state["order"]
        pos = state["pos"]
    else:
        order = torch.randperm(n_windows, generator=gen).tolist()
        pos = 0
    for _step in range(cfg.max_steps):
        idxs = []
        for _ in range(seqs):
            if pos == len(order):
                order = torch.randperm(n_windows, generator=gen).tolist()
                pos = 0
            idxs.append(order[pos])
            pos += 1
        if state is not None:
            state["order"] = order
            state["pos"] = pos
        windows = torch.stack([ids[i * cfg.context : (i + 1) * cfg.context + 1] for i in idxs])
        yield windows[:, :-1], windows[:, 1:]


def _precision(device: torch.device) -> tuple[torch.dtype, bool]:
    if device.type != "cuda":
        return torch.float32, False
    name = torch.cuda.get_device_name(0)
    if "A100" in name or "H100" in name:
        return torch.bfloat16, False
    return torch.float16, True


def _lr_at(step: int, cfg: ModelConfig) -> float:
    warmup = cfg.warmup or max(1, int(0.02 * cfg.max_steps))
    if step < warmup:
        return cfg.lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, cfg.max_steps - warmup)
    return cfg.lr * 0.5 * (1.0 + math.cos(math.pi * progress))


def _eval_loss(
    model: TinyLlama,
    ids: torch.Tensor,
    cfg: ModelConfig,
    cos: torch.Tensor,
    sin: torch.Tensor,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[float, int]:
    model.eval()
    total = 0.0
    n_tokens = 0
    with torch.no_grad():
        for start in range(0, len(ids) - 1, cfg.context):
            chunk = ids[start : start + cfg.context + 1]
            x = chunk[:-1].unsqueeze(0).to(device)
            y = chunk[1:].unsqueeze(0).to(device)
            with torch.autocast(device_type=device.type, dtype=dtype, enabled=dtype != torch.float32):
                loss_sum, count = _lm_loss(model, x, y, cos[: x.size(1)], sin[: x.size(1)])
            total += loss_sum.item() * count
            n_tokens += count
    model.train()
    return total / max(1, n_tokens), n_tokens


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def _write_checkpoint(
    run_dir: Path,
    model: TinyLlama,
    opt: torch.optim.Optimizer,
    cfg: ModelConfig,
    step: int,
    metrics: dict,
    extra: dict | None = None,
) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / "ckpt.pt"
    payload = {
        "step": step,
        "config": json.dumps(asdict(cfg), sort_keys=True),
        "model": model.state_dict(),
        "optim": opt.state_dict(),
    }
    payload.update(extra or {})
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)
    (run_dir / "train_diagnostics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return path


def _load_checkpoint(run_dir: Path) -> dict | None:
    path = run_dir / "ckpt.pt"
    if not path.exists():
        return None
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:  # noqa: BLE001
        print(f"checkpoint {path} could not be loaded ({exc}), starting over")
        return None


def train(
    cfg: ModelConfig,
    tokenizer_path: Path,
    train_jsonl: Path,
    valid_jsonl: Path,
    run_dir: Path,
) -> RunResult:
    start = time.perf_counter()
    _check_cfg(cfg)
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    gen = torch.Generator().manual_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype, use_scaler = _precision(device)
    gpu = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"

    tok, tok_file = _load_tokenizer(tokenizer_path)
    tokenizer_sha = _sha256(tok_file)
    run_dir.mkdir(parents=True, exist_ok=True)
    tokenizer_copy = run_dir / "tokenizer.json"
    if tokenizer_copy.exists() and _sha256(tokenizer_copy) != tokenizer_sha:
        raise ValueError(f"{tokenizer_copy} does not match the tokenizer used for this run")
    if tok_file.resolve() != tokenizer_copy.resolve():
        shutil.copyfile(tok_file, tokenizer_copy)
    if _sha256(tokenizer_copy) != tokenizer_sha:
        raise ValueError(f"copied tokenizer {tokenizer_copy} does not match its SHA 256")
    valid_docs = _load_docs(valid_jsonl)
    train_text = _load_text(train_jsonl)
    valid_text = "\n".join(text for _, text in valid_docs)
    train_ids = torch.tensor(_encode_text(tok, train_text), dtype=torch.long)
    valid_ids = torch.tensor(_encode_text(tok, valid_text), dtype=torch.long)
    train_bytes = len(train_text.encode("utf-8"))
    valid_bytes = len(valid_text.encode("utf-8"))
    if valid_bytes == 0 or len(valid_ids) < 2:
        raise ValueError("validation data is empty")

    vocab_size = tok.get_vocab_size()
    model = TinyLlama(cfg, vocab_size).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    nonemb = total_params - model.tok_emb.weight.numel()
    expected = non_embedding_params(cfg)
    if nonemb != expected:
        raise AssertionError(f"model has {nonemb} non-embedding params, formula says {expected}")

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, betas=(0.9, 0.95), weight_decay=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    cos, sin = _rope_cache(cfg.context, cfg.width // cfg.heads, device)
    eval_every = cfg.eval_every or max(1, cfg.max_steps // 4)
    config_hash = hashlib.sha256(json.dumps(asdict(cfg), sort_keys=True).encode()).hexdigest()

    state = _load_checkpoint(run_dir)
    losses: list[float] = []
    history: list[dict] = []
    start_step = 0
    stream_state: dict = {}
    if state is None:
        initial_loss, initial_tokens = _eval_loss(model, valid_ids, cfg, cos, sin, device, dtype)
        initial_val_bpb = bits_per_byte(initial_loss, initial_tokens, valid_bytes)
        best_val_bpb = initial_val_bpb
        val_bpb = initial_val_bpb
    else:
        saved_config = json.loads(state["config"])
        current_config = asdict(cfg)
        if saved_config != current_config:
            changed = sorted(k for k in current_config if saved_config.get(k) != current_config[k])
            raise ValueError(f"checkpoint config does not match: {', '.join(changed)}")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optim"])
        if state.get("scaler"):
            scaler.load_state_dict(state["scaler"])
        gen.set_state(state["gen"])
        torch.set_rng_state(state["torch_rng"])
        random.setstate(state["random_rng"])
        if state.get("cuda_rng") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state(state["cuda_rng"])
        start_step = state["step"]
        stream_state = state.get("stream", {})
        losses = state["losses"]
        history = state["history"]
        initial_val_bpb = state["initial_val_bpb"]
        best_val_bpb = state["best_val_bpb"]
        val_bpb = state["val_bpb"]
        start -= state["wall_time_s"]
    tokens_seen = 0
    bytes_seen = 0
    flops = 0.0
    val_bpb_by_domain: dict[str, float] = {}

    def snapshot(status: str = "ok") -> dict:
        return {
            "run_id": run_dir.name,
            "tokenizer": str(tokenizer_path),
            "tokenizer_sha": tokenizer_sha,
            "model_params_nonemb": nonemb,
            "model_params_total": total_params,
            "seed": cfg.seed,
            "budget": cfg.budget,
            "tokens_seen": tokens_seen,
            "bytes_seen": bytes_seen,
            "flops": flops,
            "val_bpb": val_bpb,
            "initial_val_bpb": initial_val_bpb,
            "best_val_bpb": best_val_bpb,
            "val_bpb_by_domain": val_bpb_by_domain,
            "train_loss_first": losses[0],
            "train_loss_last": losses[-1],
            "wall_time_s": time.perf_counter() - start,
            "gpu": gpu,
            "git_sha": _git_sha(),
            "config_hash": config_hash,
            "status": status,
            "val_history": history,
        }

    def checkpoint_state() -> dict:
        return {
            "gen": gen.get_state(),
            "stream": stream_state,
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state() if device.type == "cuda" else None,
            "random_rng": random.getstate(),
            "scaler": scaler.state_dict(),
            "losses": losses,
            "history": history,
            "initial_val_bpb": initial_val_bpb,
            "best_val_bpb": best_val_bpb,
            "val_bpb": val_bpb,
            "wall_time_s": time.perf_counter() - start,
        }

    seqs_per_step = max(1, cfg.batch_tokens // cfg.context)
    remaining = max(0, cfg.max_steps - start_step)
    for offset, (x, y) in zip(range(remaining), _batch_stream(train_ids, cfg, gen, stream_state)):
        step = start_step + offset
        lr = _lr_at(step, cfg)
        for group in opt.param_groups:
            group["lr"] = lr
        x, y = x.to(device), y.to(device)
        with torch.autocast(device_type=device.type, dtype=dtype, enabled=dtype != torch.float32):
            loss, _ = _lm_loss(model, x, y, cos, sin)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        losses.append(loss.item())
        done = step + 1
        tokens_seen = done * seqs_per_step * cfg.context
        bytes_seen = round(tokens_seen * train_bytes / len(train_ids))
        flops = 6.0 * nonemb * tokens_seen
        if done % eval_every == 0 and done < cfg.max_steps:
            val_loss, val_tokens = _eval_loss(model, valid_ids, cfg, cos, sin, device, dtype)
            val_bpb = bits_per_byte(val_loss, val_tokens, valid_bytes)
            best_val_bpb = min(best_val_bpb, val_bpb)
            history.append({"step": done, "val_bpb": val_bpb, "train_loss": losses[-1], "lr": lr})
        if cfg.checkpoint_every and done % cfg.checkpoint_every == 0:
            _write_checkpoint(run_dir, model, opt, cfg, done, snapshot("running"), checkpoint_state())

    final_loss, final_tokens = _eval_loss(model, valid_ids, cfg, cos, sin, device, dtype)
    val_bpb = bits_per_byte(final_loss, final_tokens, valid_bytes)
    best_val_bpb = min(best_val_bpb, val_bpb)
    val_bpb_by_domain = bpb_by_source(
        valid_docs,
        lambda text: tok.encode(text).ids,
        lambda ids: _eval_loss(
            model, torch.tensor(ids, dtype=torch.long), cfg, cos, sin, device, dtype
        ),
    )
    history.append(
        {"step": cfg.max_steps, "val_bpb": val_bpb, "train_loss": losses[-1], "lr": _lr_at(cfg.max_steps - 1, cfg)}
    )
    checkpoint = _write_checkpoint(run_dir, model, opt, cfg, cfg.max_steps, snapshot(), checkpoint_state())
    return RunResult(
        final_val_bpb=val_bpb,
        best_val_bpb=best_val_bpb,
        initial_val_bpb=initial_val_bpb,
        tokens_seen=tokens_seen,
        bytes_seen=bytes_seen,
        flops=flops,
        checkpoint=checkpoint,
        wall_time_s=time.perf_counter() - start,
        tokenizer_sha=tokenizer_sha,
        model_params_nonemb=nonemb,
        model_params_total=total_params,
        val_bpb_by_domain=val_bpb_by_domain,
        train_loss_first=losses[0],
        train_loss_last=losses[-1],
        gpu=gpu,
        git_sha=_git_sha(),
        config_hash=config_hash,
    )
