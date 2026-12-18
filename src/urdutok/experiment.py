from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import pandas as pd

from urdutok.paths import RUNS_DIR

if TYPE_CHECKING:
    from urdutok.model.train import RunResult

BUDGETS = frozenset({"equal_bytes", "equal_flops"})

SCHEMA_KEYS = (
    "run_id",
    "tokenizer",
    "tokenizer_sha",
    "model",
    "model_params_nonemb",
    "model_params_total",
    "seed",
    "budget",
    "tokens_seen",
    "bytes_seen",
    "target_bytes",
    "flops",
    "val_bpb",
    "val_bpb_by_domain",
    "train_loss_first",
    "train_loss_last",
    "wall_time_s",
    "gpu",
    "git_sha",
    "config_hash",
    "status",
)

_NUMERIC_KEYS = (
    "seed",
    "model_params_nonemb",
    "model_params_total",
    "tokens_seen",
    "bytes_seen",
    "target_bytes",
    "flops",
    "val_bpb",
    "train_loss_first",
    "train_loss_last",
    "wall_time_s",
)


@dataclass(frozen=True)
class RunSpec:
    tokenizer: str
    model: str
    budget: Literal["equal_bytes", "equal_flops"]
    seed: int

    @property
    def run_id(self) -> str:
        return f"{self.tokenizer}__{self.model}__{self.budget}__s{self.seed}"


def expand_grid(config: dict) -> list[RunSpec]:
    specs: dict[str, RunSpec] = {}
    for tokenizer in config["tokenizers"]:
        for model in config["models"]:
            for budget in config["budgets"]:
                for seed in config["seeds"]:
                    spec = RunSpec(tokenizer=tokenizer, model=model, budget=budget, seed=seed)
                    specs.setdefault(spec.run_id, spec)
    return list(specs.values())


def derive_steps_for_bytes(target_bytes: int, bytes_per_token: float, batch_tokens: int) -> int:
    if target_bytes <= 0 or bytes_per_token <= 0 or batch_tokens <= 0:
        raise ValueError("target_bytes, bytes_per_token and batch_tokens must be positive")
    return max(1, round(target_bytes / bytes_per_token / batch_tokens))


def bytes_per_token(tokenizer_path: Path, corpus_path: Path) -> float:
    from tokenizers import Tokenizer

    tokenizer_file = Path(tokenizer_path) / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tokenizer_file))
    text = "\n".join(
        json.loads(line)["text"]
        for line in Path(corpus_path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    )
    n_tokens = len(tokenizer.encode(text).ids)
    if n_tokens == 0:
        raise ValueError("tokenizer produced no tokens for the corpus")
    return len(text.encode("utf-8")) / n_tokens


def validate_metrics(d: dict) -> None:
    missing = sorted(set(SCHEMA_KEYS) - set(d))
    extra = sorted(set(d) - set(SCHEMA_KEYS))
    if missing or extra:
        raise ValueError(f"metrics schema mismatch: missing={missing} extra={extra}")
    for key in _NUMERIC_KEYS:
        value = d[key]
        if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
            raise ValueError(f"{key} must be a finite number, got {value!r}")


def metrics_record(spec: RunSpec, result: RunResult, target_bytes: int = 0) -> dict:
    record = {
        "run_id": spec.run_id,
        "tokenizer": spec.tokenizer,
        "tokenizer_sha": result.tokenizer_sha,
        "model": spec.model,
        "model_params_nonemb": result.model_params_nonemb,
        "model_params_total": result.model_params_total,
        "seed": spec.seed,
        "budget": spec.budget,
        "tokens_seen": result.tokens_seen,
        "bytes_seen": result.bytes_seen,
        "target_bytes": target_bytes,
        "flops": result.flops,
        "val_bpb": result.final_val_bpb,
        "val_bpb_by_domain": result.val_bpb_by_domain,
        "train_loss_first": result.train_loss_first,
        "train_loss_last": result.train_loss_last,
        "wall_time_s": result.wall_time_s,
        "gpu": result.gpu,
        "git_sha": result.git_sha,
        "config_hash": result.config_hash,
        "status": "ok",
    }
    validate_metrics(record)
    return record


def run(spec: RunSpec, paths: dict) -> RunResult:
    if spec.budget not in BUDGETS:
        raise ValueError(f"unknown budget {spec.budget!r}, expected one of {sorted(BUDGETS)}")
    model_configs = paths.get("models", {})
    if spec.model not in model_configs:
        raise ValueError(f"no model config for {spec.model!r} in paths['models']")
    flops_target = paths.get("flops_target")
    if spec.budget == "equal_flops" and flops_target is None:
        raise ValueError("equal_flops budget requires paths['flops_target']")

    from urdutok.model.train import ModelConfig, non_embedding_params, train

    cfg = ModelConfig(**model_configs[spec.model])
    cfg.budget = spec.budget
    cfg.seed = spec.seed
    target_bytes = 0

    if spec.budget == "equal_flops":
        tokens = flops_target / (6 * non_embedding_params(cfg))
        cfg.max_steps = max(1, round(tokens / cfg.batch_tokens))
    else:
        if paths.get("target_bytes") is None:
            raise ValueError("equal_bytes budget requires paths['target_bytes']")
        target_bytes = int(paths["target_bytes"])
        cfg.max_steps = derive_steps_for_bytes(
            target_bytes,
            bytes_per_token(Path(paths["tokenizers_dir"]) / spec.tokenizer, Path(paths["train_jsonl"])),
            cfg.batch_tokens,
        )

    run_dir = Path(paths.get("runs_dir", RUNS_DIR)) / spec.run_id
    result = train(
        cfg,
        Path(paths["tokenizers_dir"]) / spec.tokenizer,
        Path(paths["train_jsonl"]),
        Path(paths["valid_jsonl"]),
        run_dir,
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    record = metrics_record(spec, result, target_bytes)
    (run_dir / "metrics.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    return result


def summarize(runs_dir: Path) -> pd.DataFrame:
    records = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(Path(runs_dir).glob("*/metrics.json"))
    ]
    return pd.DataFrame(records)
