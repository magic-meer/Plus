# Data card

## Source
- Urdu Wikipedia, Hugging Face dataset `wikimedia/wikipedia`, configuration `20231101.ur`, snapshot of 1 November 2023, downloaded from the Hub. Publisher: Wikimedia Foundation.
- English and Hindi Wikipedia, same dataset and snapshot date, configurations `20231101.en` and `20231101.hi`, streamed for the multilingual tokenizer arm only.
- FLORES-200 devtest, `urd_Arab` and `eng_Latn`, from Meta's official `flores200_dataset.tar.gz` release, used only for the premium metric.

## Licence
Wikipedia text is CC BY-SA 4.0. The repository does not redistribute the full corpus; it keeps derived artifacts only (tokenizer files, a held out sample) with attribution in `artifacts/README.md`.

## Size
- 200,154 articles available; 200k ingested for the first pipeline run and 120k for the GPU grid.
- About 391 MB of raw text at 200k articles.
- After cleaning and near duplicate removal: 177,531 train, 1,811 validation, 1,813 test documents (362 MB of training text) at 200k articles.

## Cleaning steps (in order)
1. Unicode NFKC normalization.
2. Arabic yeh and kaf unified to Urdu forms; alef maksura to yeh.
3. Tatweel and zero width joiners removed; zero width non joiner replaced by a space (policy).
4. Diacritics removed.
5. Whitespace collapsed.
6. Documents with less than 60 percent Arabic script characters dropped.
7. Exact and near duplicates removed (MinHash LSH over character shingles, 0.85 threshold), globally across sources.
8. Split by document: 98 percent train, 1 percent validation, 1 percent test, fixed seed 42.

## Counts before and after cleaning
Raw parquet at 200k articles is 167,627,869 bytes compressed. Ingested JSONL text is 391,132,957 bytes. After cleaning and deduplication the training split is 362,627,383 bytes. The per stage counts are printed by the pipeline in the Kaggle notebook logs (`docs/REPRODUCE.md`).

## Sample of cleaned text
See `artifacts/eval/urdu_heldout.txt` (normalized, held out articles).

## Known issues
- Wiki template text ("references", "see also") is frequent in the corpus.
- Some articles mix English interface text with Urdu prose.
- Deduplication is approximate (MinHash), so a small amount of near duplication may remain.
