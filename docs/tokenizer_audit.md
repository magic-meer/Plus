# Urdu tokenizer audit

`premium` = Urdu tokens / English tokens on the same FLORES-200 parallel
sentences (`urd_Arab` vs `eng_Latn`). 1.0 would be parity. `fertility` =
tokens per whitespace word.

## Measured by us

Run on Kaggle (Tesla T4) with `urdutok.tokenizer.audit`, `configs/frontier.yaml`
pinned by revision, 2,000 Urdu Wikipedia samples and Meta's official
`flores200_dataset.tar.gz`.

| model | vocab | fertility | bytes/token | Renyi | premium |
|---|---|---|---|---|---|
| gpt-oss-20b | 200,019 | 1.6337 | 5.0981 | 0.4177 | 1.6527 |
| DeepSeek-V3.2 | 128,815 | 2.2658 | 3.6758 | 0.3700 | 2.3648 |

Skipped by us: Qwen4-35B-A3B (custom tokenizer code, `trust_remote_code`
required, not enabled), Gemma-3-12B-IT, Aya-Expanse-8B and Llama-3.3-70B-Instruct
(Hugging Face gated, no `HF_TOKEN` in the run).

## From published sources (cited, not measured by us)

FLORES-200 premium for frontier tokenizers, as published:

| tokenizer | vocab | premium | source |
|---|---|---|---|
| XLM-R | 250,002 | 1.234 | Petrov et al. 2023, tokenization counts |
| mBART-50 | - | 1.234 | Petrov et al. 2023 |
| MuRIL | 197,258 | 1.26 | Petrov et al. 2023, Table 3 |
| M2M-100 | - | 1.297 | Petrov et al. 2023 |
| NLLB-200 | 256K | 1.302 | Petrov et al. 2023 |
| mT5 | - | 1.520 | Petrov et al. 2023 |
| **Gemma 3 / Gemma 4** | 262,144 | **1.500** | token-tax dataset (2026 counts) |
| Gemini 4 Argon | - | 1.634 | token-tax dataset |
| **o200k (GPT-4o / GPT-5)** | 200,019 | **1.653** | token-tax dataset |
| Mistral Tekken | - | 1.755 | token-tax dataset |
| Llama 4 | - | 1.887 | token-tax dataset |
| Qwen 3.5 | - | 1.945 | token-tax dataset |
| Claude | - | 2.362 | token-tax dataset |
| DeepSeek V4 | - | 2.400 | token-tax dataset |
| Llama 3 | 128K | 3.109 | token-tax dataset |
| Qwen 3 | 151,643 | 3.183 | token-tax dataset |
| cl100k (GPT-4 2023) | 100K | 4.375 | token-tax dataset |

Urdu-native tokenizers (fertility, not premium):

| tokenizer | vocab | fertility | source |
|---|---|---|---|
| UrduLM-32k BPE | 32,000 | 1.11 | UrduLM, arXiv:2601.17664, Table 1 |
| Markhor Qwen3-Urdu | 151,643 | 1.16 | Markhor, ACL Anthology 2026.findings-aacl.114 |

## Sources

- Petrov, La Malfa, Torr, Bibi (2023). Language Model Tokenizers Introduce
  Unfairness Between Languages. NeurIPS. https://arxiv.org/abs/2305.15425
- `token-tax` FLORES-200 token counts (2026): https://huggingface.co/datasets/sara-moricz/token-tax
- Tokenizer tax analysis: https://arxiv.org/abs/2607.24276
- UrduLM: https://arxiv.org/abs/2601.17664
- Markhor: https://aclanthology.org/2026.findings-aacl.114/

## Reading

- Urdu costs 1.5 to 4.4 times English across tokenizers; the best frontier
  result published is Gemma 3/4 at 1.50 and the best Urdu-trained 32K tokenizer
  reaches fertility 1.11. Parity is unreached.
- Premium is meaningful only when the English baseline is in-distribution for
  the tokenizer being measured; for monolingual Urdu tokenizers, compare Urdu
  fertility instead (see `docs/tokenizer_benchmark.md`).
