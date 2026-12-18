from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from urdutok.experiment import summarize

N_BOOTSTRAP = 1000
SEED = 0
FIGURE_NAMES = (
    "fig_1_tokenizer_benchmark.png",
    "fig_2_bpb_vs_flops.png",
    "fig_3_downstream.png",
)


def _band(values: pd.Series, n_boot: int = N_BOOTSTRAP, seed: int = SEED) -> tuple[float, float, float]:
    data = values.to_numpy(dtype=float)
    if data.size == 0:
        return (float("nan"), float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, data.size, size=(n_boot, data.size))
    means = data[draws].mean(axis=1)
    return float(data.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _save(fig: plt.Figure, path: Path) -> Path:
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def _placeholder(path: Path, message: str) -> Path:
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.axis("off")
    ax.text(0.5, 0.5, message, ha="center", va="center", fontsize=12, color="dimgray")
    return _save(fig, path)


def _tokenizer_benchmark(runs: pd.DataFrame, path: Path) -> Path:
    if runs.empty or not {"tokenizer", "val_bpb"}.issubset(runs.columns):
        return _placeholder(path, "No tokenizer runs yet")
    labels, means, lower, upper = [], [], [], []
    for tokenizer, group in runs.groupby("tokenizer", sort=True):
        mean, low, high = _band(group["val_bpb"])
        labels.append(str(tokenizer))
        means.append(mean)
        lower.append(mean - low)
        upper.append(high - mean)
    fig, ax = plt.subplots(figsize=(7, 3.5))
    positions = np.arange(len(labels))
    ax.bar(positions, means, color="tab:blue", alpha=0.8)
    ax.errorbar(positions, means, yerr=[lower, upper], fmt="none", ecolor="black", capsize=4)
    ax.set_xticks(positions, labels, rotation=30, ha="right")
    ax.set_ylabel("Mean validation BPB")
    ax.set_title("Tokenizer benchmark (95% bootstrap band)")
    fig.tight_layout()
    return _save(fig, path)


def _bpb_vs_flops(runs: pd.DataFrame, path: Path) -> Path:
    needed = {"tokenizer", "model", "budget", "flops", "val_bpb"}
    if runs.empty or not needed.issubset(runs.columns):
        return _placeholder(path, "No training runs yet")
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for (tokenizer, model, budget), group in runs.groupby(["tokenizer", "model", "budget"], sort=True):
        mean, low, high = _band(group["val_bpb"])
        flops = float(group["flops"].mean())
        ax.errorbar(
            flops,
            mean,
            yerr=[[mean - low], [high - mean]],
            fmt="o",
            capsize=4,
            label=f"{tokenizer} / {budget}",
        )
    if (runs["flops"] > 0).all():
        ax.set_xscale("log")
    ax.set_xlabel("Training FLOPs")
    ax.set_ylabel("Validation BPB")
    ax.set_title("BPB vs FLOPs (mean with 95% bootstrap band)")
    ax.legend(fontsize="small")
    fig.tight_layout()
    return _save(fig, path)


def _downstream(runs: pd.DataFrame, path: Path) -> Path:
    if runs.empty or "val_bpb_by_domain" not in runs.columns:
        return _placeholder(path, "No downstream metrics yet")
    records = [
        {"tokenizer": row["tokenizer"], "domain": domain, "bpb": float(bpb)}
        for _, row in runs.iterrows()
        if isinstance(row["val_bpb_by_domain"], dict)
        for domain, bpb in row["val_bpb_by_domain"].items()
    ]
    if not records:
        return _placeholder(path, "No downstream metrics yet")
    table = pd.DataFrame(records)
    domains = sorted(table["domain"].unique())
    tokenizers = sorted(table["tokenizer"].unique())
    width = 0.8 / len(tokenizers)
    fig, ax = plt.subplots(figsize=(7, 3.5))
    for index, tokenizer in enumerate(tokenizers):
        subset = table[table["tokenizer"] == tokenizer]
        means = [subset.loc[subset["domain"] == domain, "bpb"].mean() for domain in domains]
        ax.bar(np.arange(len(domains)) + index * width, means, width=width, label=str(tokenizer))
    ax.set_xticks(np.arange(len(domains)) + width * (len(tokenizers) - 1) / 2, domains)
    ax.set_ylabel("Validation BPB")
    ax.set_title("Downstream validation BPB by domain")
    ax.legend(fontsize="small")
    fig.tight_layout()
    return _save(fig, path)


def main(runs_dir: Path, out_dir: Path) -> list[Path]:
    runs_dir = Path(runs_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    runs = summarize(runs_dir) if runs_dir.is_dir() else pd.DataFrame()
    if "status" in runs.columns:
        runs = runs[runs["status"] == "ok"]
    paths = [out_dir / name for name in FIGURE_NAMES]
    _tokenizer_benchmark(runs, paths[0])
    _bpb_vs_flops(runs, paths[1])
    _downstream(runs, paths[2])
    return paths


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render UrduTok figures from runs/.")
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, default=Path("report/figures"))
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = _parse_args()
    for figure in main(args.runs, args.out):
        print(figure)
