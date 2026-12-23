"""One minute demo: tokenize Urdu sentences with our tokenizer and a GPT tokenizer.

Run from the project root:
    uv run python submission/demo_tokenize.py

The GPT comparison uses tiktoken (o200k_base, the GPT-4o / GPT-5 tokenizer) when
it is installed; otherwise that column is skipped.
"""

from __future__ import annotations

import pathlib

from tokenizers import Tokenizer

OURS = pathlib.Path(__file__).resolve().parents[1] / "artifacts" / "tokenizers" / "ur-bpe-32k" / "tokenizer.json"

SENTENCES = [
    "اردو زبان بہت خوبصورت ہے",
    "میں کامسٹس یونیورسٹی میں پڑھتا ہوں",
    "پاکستان کی آبادی بہت زیادہ ہے",
]


def gpt_tokenizer():
    try:
        import tiktoken
    except ImportError:
        return None, "tiktoken not installed"
    return tiktoken.get_encoding("o200k_base"), "o200k_base"


def main() -> None:
    ours = Tokenizer.from_file(str(OURS))
    gpt, gpt_name = gpt_tokenizer()
    print(f"{'sentence':<42} {'ours':>6} {'GPT':>6}")
    for sentence in SENTENCES:
        n_ours = len(ours.encode(sentence).ids)
        n_gpt = len(gpt.encode(sentence)) if gpt else "-"
        print(f"{sentence:<42} {n_ours:>6} {n_gpt!s:>6}")
    if not gpt:
        print(f"(GPT column skipped: {gpt_name})")


if __name__ == "__main__":
    main()
