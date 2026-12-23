from __future__ import annotations

import argparse
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tokenizers import Tokenizer

from urdutok.tokenizer import metrics

ARMS = {
    "byte-control": "Byte control",
    "ur-bpe-16k": "Urdu BPE 16k",
    "ur-bpe-32k": "Urdu BPE 32k",
    "ur-bpe-48k": "Urdu BPE 48k",
    "ur-unigram-32k": "Urdu Unigram 32k",
}


def collect(tokenizers_dir: pathlib.Path, heldout: pathlib.Path) -> tuple[list[str], list[float], list[float]]:
    texts = [line for line in heldout.read_text(encoding="utf-8").splitlines() if line.strip()]
    names, fertility, bytes_per_token = [], [], []
    for path in sorted(tokenizers_dir.glob("*/tokenizer.json")):
        arm = path.parent.name
        tok = Tokenizer.from_file(str(path))
        names.append(ARMS.get(arm, arm))
        fertility.append(metrics.fertility(tok, texts))
        bytes_per_token.append(metrics.bytes_per_token(tok, texts))
    return names, fertility, bytes_per_token


def bar(values: list[float], names: list[str], ylabel: str, title: str, path: pathlib.Path) -> pathlib.Path:
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.bar(names, values, color="#3b6ea5")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.tick_params(axis="x", rotation=20)
    for i, v in enumerate(values):
        ax.text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def training_curves(results_dir: pathlib.Path, path: pathlib.Path) -> pathlib.Path:
    budgets = ["equal_bytes", "equal_flops"]
    arms = [("ur-bpe-32k", "Urdu 32k", "#3b6ea5"), ("multi-bpe-32k", "Multilingual 32k", "#c46a1b")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    for ax, budget in zip(axes, budgets):
        for arm, label, color in arms:
            curves = []
            for seed in range(3):
                p = results_dir / f"{arm}__proxy-30m__{budget}__s{seed}.train_diagnostics.json"
                if not p.exists():
                    continue
                history = json.loads(p.read_text(encoding="utf-8"))["val_history"]
                steps = [h["step"] for h in history]
                values = [h["val_bpb"] for h in history]
                ax.plot(steps, values, color=color, alpha=0.3, linewidth=1)
                curves.append(values)
            if curves:
                mean = [sum(v) / len(v) for v in zip(*curves)]
                ax.plot(steps, mean, color=color, linewidth=2, label=label)
        ax.set_title(budget.replace("_", " "))
        ax.set_xlabel("training step")
        ax.set_ylabel("validation BPB")
        ax.legend(fontsize="small")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Render the report charts from committed tokenizer artifacts.")
    parser.add_argument("--tokenizers", type=pathlib.Path, default=pathlib.Path("artifacts/tokenizers"))
    parser.add_argument("--heldout", type=pathlib.Path, default=pathlib.Path("artifacts/eval/urdu_heldout.txt"))
    parser.add_argument("--out", type=pathlib.Path, default=pathlib.Path("report/figures"))
    parser.add_argument("--results", type=pathlib.Path, default=pathlib.Path("docs/results/v8"))
    args = parser.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    names, fertility, bytes_per_token = collect(args.tokenizers, args.heldout)
    print(bar(fertility, names, "tokens per word", "Fertility on held out Urdu text", args.out / "fig_fertility.png"))
    print(bar(bytes_per_token, names, "bytes per token", "Bytes per token on held out Urdu text", args.out / "fig_bytes_per_token.png"))
    print(training_curves(args.results, args.out / "fig_training_curves.png"))


if __name__ == "__main__":
    main()
