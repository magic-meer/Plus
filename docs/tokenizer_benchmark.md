# Urdu tokenizer sweep: intrinsic benchmark

Measured on Google Colab (Tesla T4), 2026-12-19, with `urdutok.tokenizer.metrics`.

**Corpus.** 2,000 Urdu Wikipedia articles (`wikimedia/wikipedia`, `20231101.ur`),
normalized with `NormalizePolicy()` before measuring (all tokenizers were trained
on normalized text, so measuring raw text would be unfair to all of them).

**FLORES.** FLORES-200 devtest, `urd_Arab` vs `eng_Latn`, from Meta's official
`flores200_dataset.tar.gz`.

**Training corpus.** 33 MB of the Urdu train split per Urdu arm; the multilingual arm
mixes 33 MB each of Urdu, English and Hindi Wikipedia (equal bytes).

| arm | vocab | fertility (tok/word) | bytes/token | chars/token | Renyi eff | FLORES premium |
|---|---|---|---|---|---|---|
| byte-control | 256 | 8.254 | 1.000 | 0.566 | 0.426 | 1.754 |
| multi-bpe-32k | 32,768 | 1.300 | 6.348 | 3.591 | 0.470 | 1.216 |
| ur-bpe-16k | 16,384 | 1.261 | 6.546 | 3.703 | 0.499 | 0.603 |
| ur-bpe-32k | 32,768 | 1.195 | 6.905 | 3.906 | 0.458 | 0.682 |
| ur-bpe-48k | 49,152 | 1.174 | 7.028 | 3.976 | 0.438 | 0.745 |
| ur-unigram-32k | 32,768 | 1.359 | 6.073 | 3.436 | 0.437 | 0.717 |

## Findings

1. **Same vocab, Urdu-trained beats multilingual on Urdu:** at 32,768 vocab the
   Urdu-only BPE needs 1.195 tokens per word versus 1.300 for the multilingual
   BPE, 8.1% fewer, and packs 8.8% more bytes per token (6.905 vs 6.348).
2. **Bigger vocab has diminishing returns:** 32k to 48k cuts fertility only
   1.7% (1.195 to 1.174), while 16k to 32k cuts it 5.2%. This agrees with the
   DunbaaBERT finding that 96k did not beat 32k downstream.
3. **Unigram is worse than BPE here:** 1.359 at the same 32k vocab.
4. **Byte level is 7x worse** than the 32k Urdu BPE, as expected, and serves as
   the positive control.

## Methodological warning: do not compare premium across these arms

For a monolingual Urdu tokenizer, the English baseline in the premium ratio is
out of distribution (the tokenizer was never trained on English), so its
denominator is inflated and the premium looks artificially good (below 1.0).
Premium is meaningful for comparing tokenizers trained on comparable mixtures
(the multilingual arm, frontier models), not for mono vs multi. The fair
cross-arm statistic is **Urdu fertility on Urdu text**, which is what finding 1
uses.

## Pre-tokenizer finding

The first sweep used the naive Urdu regex
`[\u0600-\u06ff\u200c]+|[A-Za-z]+|\d+|\s+|[^\s\w]+`. Isolating whitespace makes
every inter-word space its own token, which inflated fertility by about 1 token
per word (16k arm: 2.199 before, 1.261 after switching to the GPT-4 regex). All
reported numbers use one pre-tokenizer (GPT-4 regex) for every arm so the
comparison is not confounded by pre-tokenization.
