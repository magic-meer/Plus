from __future__ import annotations

import argparse
import pathlib

import pyarrow.parquet as pq

from urdutok.data.clean import NormalizePolicy, normalize_urdu
from urdutok.tokenizer.train import load_specs, mix_multilingual, train_tokenizer

TRAIN_ARTICLES = (0, 5000)
EVAL_ARTICLES = (6000, 7000)


def read_articles(parquet_path: pathlib.Path, start: int, end: int) -> list[str]:
    texts = pq.read_table(parquet_path, columns=["text"]).column("text").to_pylist()
    return [t for t in texts[start:end] if t and t.strip()]


def write_corpus(texts: list[str], policy: NormalizePolicy, path: pathlib.Path) -> pathlib.Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(normalize_urdu(t, policy) for t in texts), encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train every tokenizer arm and write a held out Urdu sample.")
    parser.add_argument("--parquet", type=pathlib.Path, required=True)
    parser.add_argument("--en", type=pathlib.Path, default=None)
    parser.add_argument("--hi", type=pathlib.Path, default=None)
    parser.add_argument("--specs", type=pathlib.Path, default=pathlib.Path("configs/tokenizers.yaml"))
    parser.add_argument("--out", type=pathlib.Path, default=pathlib.Path("artifacts/tokenizers"))
    parser.add_argument("--heldout", type=pathlib.Path, default=pathlib.Path("artifacts/eval/urdu_heldout.txt"))
    parser.add_argument("--work", type=pathlib.Path, default=pathlib.Path("/tmp/urdutok_corpora"))
    args = parser.parse_args(argv)

    policy = NormalizePolicy()
    urdu = write_corpus(read_articles(args.parquet, *TRAIN_ARTICLES), policy, args.work / "urdu.txt")
    heldout = "\n".join(
        normalize_urdu(t, policy) for t in read_articles(args.parquet, *EVAL_ARTICLES)
    )
    args.heldout.parent.mkdir(parents=True, exist_ok=True)
    args.heldout.write_text(heldout, encoding="utf-8")

    mixed = None
    if args.en is not None and args.hi is not None:
        en = write_corpus(args.en.read_text(encoding="utf-8").splitlines(), policy, args.work / "en.txt")
        hi = write_corpus(args.hi.read_text(encoding="utf-8").splitlines(), policy, args.work / "hi.txt")
        mixed = mix_multilingual(urdu, {"en": en, "hi": hi}, args.work / "mixed.txt")

    for spec in load_specs(args.specs):
        if spec.corpus == "multilingual" and mixed is None:
            print(f"{spec.name}: skipped, needs --en and --hi")
            continue
        corpus = urdu if spec.corpus == "urdu" else mixed
        print(spec.name, train_tokenizer(spec, corpus, args.out / spec.name))


if __name__ == "__main__":
    main()
