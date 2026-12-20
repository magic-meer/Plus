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

## v4 run (equal bytes, seed 1)

| run | tokens_seen | bytes_seen | val BPB |
|---|---|---|---|
| ur-bpe-32k__proxy-30m__equal_bytes__s1 | 7,053,312 | 49,987,279 | **2.7560** |
| multi-bpe-32k__proxy-30m__equal_bytes__s1 | 7,561,216 | 49,997,833 | 1.1882 |

The Urdu arm's seed 1 hit a loss spike (final train loss 13.82 vs 6.24 at seed 0;
same tokenizer SHA, same tokens and FLOPs). The multilingual arm is stable
across its two seeds (1.1725, 1.1882). Seed spread of the Urdu arm is at least
1.22 to 2.76, so single-seed Urdu numbers are not interpretable.

## v5 run (equal FLOPs, seed 0 - the pre-registered H2 test)

Target FLOPs 3.0e15, 17,121,280 tokens per arm.

| run | bytes_seen | val BPB | wall time |
|---|---|---|---|
| ur-bpe-32k__proxy-30m__equal_flops__s0 | 121,896,284 | **0.9929** | 846 s |
| multi-bpe-32k__proxy-30m__equal_flops__s0 | 113,697,308 | 0.9936 | 858 s |

- H2 (>=1% BPB improvement at equal FLOPs) is **not met**: the difference is
  0.07%, far below the threshold and within noise. The Urdu arm saw 7.2% more
  bytes for the same compute.
- Combined with the equal-bytes result, the picture is H3: the Urdu tokenizer
  is a **throughput/efficiency** win (more bytes per FLOP), not a
  per-byte-quality win at 100M-parameter scale.

## Failed runs

- `ur-bpe-32k__proxy-30m__equal_bytes__s2` and its multilingual twin failed in
  version 5 with an unretrieved traceback (the run logs were not part of the
  notebook output). Not yet explained; the notebook should print `failure.json`
  to stdout on failure.

## Pending

- equal-FLOPs pair, seed 1 (seed spread of the H2 comparison)
- equal-bytes seed 2 (retry with visible traceback)
- More seeds for the unstable Urdu arm
- Full frontier audit table (needs HF_TOKEN for gated models)
