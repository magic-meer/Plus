from __future__ import annotations

import argparse
import json
import pathlib

from tokenizers import Tokenizer

from urdutok.tokenizer import metrics

MIN_HELDOUT_LINES = 100


def word_count(texts: list[str]) -> int:
    return sum(len(t.split()) for t in texts)


def load_tokenizers(directory: pathlib.Path) -> dict[str, Tokenizer]:
    return {
        path.parent.name: Tokenizer.from_file(str(path))
        for path in sorted(directory.glob("*/tokenizer.json"))
    }


def render(rows: list[dict], words: int, heldout: pathlib.Path) -> str:
    lines = [
        "# Urdu tokenizer benchmark",
        "",
        f"Evaluation text: `{heldout}` (held out, never used to train the tokenizers).",
        f"A word is one whitespace separated run of characters; {words} words were counted.",
        "Fertility is tokens per word. Bytes per token and characters per token are corpus totals.",
        "",
        "| tokenizer | vocab | fertility | bytes per token | chars per token | Renyi |",
        "|---|---|---|---|---|---|",
    ]
    for row in rows:
        lines.append(
            "| {name} | {vocab} | {fertility:.3f} | {bytes_per_token:.3f} | {chars_per_token:.3f} | {renyi:.3f} |".format(**row)
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Benchmark trained Urdu tokenizers on held out text.")
    parser.add_argument("--tokenizers", type=pathlib.Path, default=pathlib.Path("artifacts/tokenizers"))
    parser.add_argument("--heldout", type=pathlib.Path, default=pathlib.Path("artifacts/eval/urdu_heldout.txt"))
    parser.add_argument("--out", type=pathlib.Path, default=pathlib.Path("docs/tokenizer_benchmark.md"))
    args = parser.parse_args(argv)

    texts = [line for line in args.heldout.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(texts) < MIN_HELDOUT_LINES:
        raise SystemExit(f"held out sample too small: {len(texts)} lines")
    words = word_count(texts)

    rows = []
    for name, tok in load_tokenizers(args.tokenizers).items():
        rows.append(
            {
                "name": name,
                "vocab": tok.get_vocab_size(),
                "fertility": metrics.fertility(tok, texts),
                "bytes_per_token": metrics.bytes_per_token(tok, texts),
                "chars_per_token": metrics.char_per_token(tok, texts),
                "renyi": metrics.renyi_efficiency(tok, texts),
            }
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(render(rows, words, args.heldout), encoding="utf-8")
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
