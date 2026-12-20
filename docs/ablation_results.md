# UrduTok ablation results (running log)

Platform: Kaggle notebook `meheralimeer/urdutok-grid`, Tesla T4, code from
`github.com/magic-meer/Plus`. Model: `proxy-30m` (29,206,080 non-embedding
params, 48,080,448 total). Corpus: Urdu Wikipedia, cleaned and deduped
(120k articles ingested for the grid runs). Tokenizers trained on the same
capped corpora (33MB per language for the mixed arm).

Raw metric records live in the Kaggle notebook outputs; the first four are
also saved under `docs/results/`.

## Equal bytes (target 50,000,000 bytes)

| seed | ur-bpe-32k | multi-bpe-32k |
|---|---|---|
| 0 | 1.2242 | 1.1725 |
| 1 | 2.7560 | 1.1882 |
| 2 | 2.3141 | 1.1930 |
| **mean** | **2.098** | **1.185** |
| **max - min** | **1.53** | **0.02** |

## Equal FLOPs (target 3.0e15)

| seed | ur-bpe-32k | multi-bpe-32k |
|---|---|---|
| 0 | 0.9929 | 0.9936 |
| 1 | 1.0606 | 1.0077 |
| 2 | 0.9974 | 1.0024 |
| **mean** | **1.017** | **1.001** |
| **max - min** | **0.068** | **0.014** |

## Verdict on the pre-registered hypotheses

- **H1 (cost): supported.** At equal bytes the Urdu-trained tokenizer needs
  6.7% fewer tokens (7.05M vs 7.56M), i.e. it moves ~7% more bytes per FLOP.
- **H2 (>=1% BPB gain at equal FLOPs): not supported.** The multilingual arm
  is at least as good on average (1.001 vs 1.017) and its seed spread is 4.8x
  smaller; the Urdu mean is dragged by one spiking seed. No consistent
  quality advantage for the Urdu tokenizer at this scale.
- **H3 (efficiency vs quality): supported.** At equal bytes the Urdu arm does
  less compute for the same text but scores worse BPB; at equal compute the
  arms are within noise. The tokenizer's advantage is throughput, not
  per-byte quality at 30M non-embedding parameters.

## Caveats

- The Urdu arm is unstable: 2 of 3 equal-bytes seeds hit a loss spike
  (BPB 2.3-2.8 vs 1.2 for the one clean seed). Likely fp16 instability on the
  T4, not a tokenizer property, but it is unconfirmed.
- n = 3 seeds per cell; the equal-FLOPs difference is within one seed's
  spread.
- Seed-2 runs initially failed with `unknown run id(s)` because `grid.yaml`
  declared only seeds 0-1; fixed in commit `f031e6a`.
