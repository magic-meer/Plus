# UrduTok ablation results (running log)

Platform: Kaggle notebook `meheralimeer/urdutok-grid`, Tesla T4, code from
`github.com/magic-meer/Plus`. Model: `proxy-30m` (29,206,080 non-embedding
params, 48,080,448 total). Corpus: Urdu Wikipedia, cleaned and deduped
(177,531 train / 1,811 valid / 1,813 test docs at 200k ingested articles;
later runs ingest 120k for speed). Tokenizers trained on the same capped
corpora (33MB per language for the mixed arm).

## v3 run (equal bytes, seed 0)

Target bytes: 50,000,000.

| run | tokens_seen | bytes_seen | FLOPs | val BPB | wall time |
|---|---|---|---|---|---|
| ur-bpe-32k__proxy-30m__equal_bytes__s0 | 7,053,312 | 49,987,279 | 1.236e15 | 1.2242 | 420 s |
| multi-bpe-32k__proxy-30m__equal_bytes__s0 | 7,561,216 | 49,997,833 | 1.325e15 | 1.1725 | 449 s |

Raw records: `docs/results/` (downloaded `*.metrics.json`).

## Reading

- At equal bytes the Urdu-trained tokenizer produces 6.7% fewer tokens
  (7.05M vs 7.56M), i.e. it does 6.7% less compute for the same text.
- It does NOT convert that into better compression: the multilingual arm
  reaches 4.2% lower bits-per-byte (1.1725 vs 1.2242).
- This is the efficiency-vs-quality split the design pre-registered (H3):
  equal-bytes favors the higher-fertility tokenizer on compute, so the
  equal-bytes comparison cannot settle quality. The pre-registered H2 test
  is the equal-FLOPs pair, where both arms see the same number of tokens
  and the Urdu arm sees more bytes.

## Pending

- equal-FLOPs pair, seed 0 (H2, the pre-registered primary comparison)
- equal-bytes pair, seed 1 (seed spread)
