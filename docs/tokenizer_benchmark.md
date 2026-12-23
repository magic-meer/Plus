# Urdu tokenizer benchmark

Evaluation text: `artifacts/eval/urdu_heldout.txt` (held out, never used to train the tokenizers).
A word is one whitespace separated run of characters; 578709 words were counted.
Fertility is tokens per word. Bytes per token and characters per token are corpus totals.

| tokenizer | vocab | fertility | bytes per token | chars per token | Renyi |
|---|---|---|---|---|---|
| byte-control | 256 | 8.346 | 1.000 | 0.572 | 0.430 |
| ur-bpe-16k | 16384 | 1.266 | 6.594 | 3.773 | 0.500 |
| ur-bpe-32k | 32768 | 1.212 | 6.888 | 3.941 | 0.460 |
| ur-bpe-48k | 49152 | 1.192 | 7.002 | 4.006 | 0.441 |
| ur-unigram-32k | 32768 | 1.350 | 6.181 | 3.537 | 0.457 |
