# Artifacts

## tokenizers/

Trained tokenizer files, one folder per arm (`tokenizer.json`), produced by:

```bash
uv run python scripts/train_tokenizers.py --parquet /path/to/20231101.ur.parquet
```

Source text: the Urdu edition of Wikipedia, Hugging Face dataset
`wikimedia/wikipedia`, configuration `20231101.ur` (Wikimedia Foundation,
CC BY-SA 4.0). Articles 0 to 5000 are used for training; articles 6000 to
7000 are held out and never seen by the tokenizers.

The tokenizers are lossless: text is mapped to bytes (256 symbols) and then
to subword pieces, so any character, including emoji and the rupee sign,
round-trips exactly. The normalization policy (Unicode folding, Arabic letter
unification, diacritic removal, zero width non joiner handling) is part of the
tokenizer itself, so encoding applies the same preprocessing as the project
experiments.

The multilingual arm (`multi-bpe-32k`) needs English and Hindi text and is
trained in the GPU notebook (`--en`, `--hi`); it is not committed here.

## eval/

`urdu_heldout.txt`: normalized text of Wikipedia articles 6000 to 7000,
used by `scripts/tokenizer_benchmark.py` to measure fertility and bytes per
token. Same source and license as above.
