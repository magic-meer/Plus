# Urdu tokenizer audit (frontier models)

Generated on Google Colab, 2026-12-19, by `python -m urdutok.tokenizer.audit`
with `configs/frontier.yaml` (every model pinned by revision), Urdu samples
from 2,000 Urdu Wikipedia articles (`wikimedia/wikipedia`, `20231101.ur`)
and FLORES-200 devtest (`urd_Arab` vs `eng_Latn`) from Meta's official
`flores200_dataset.tar.gz`.

`premium` = Urdu tokens / English tokens on the same parallel sentences
(1.0 would be parity). `fertility` = tokens per whitespace word.

| name | vocab | fertility | bytes_per_token | renyi | premium | status |
|---|---|---|---|---|---|---|
| gpt-oss-20b | 200019.0000 | 1.6337 | 5.0981 | 0.4177 | 1.6527 | OK |
| DeepSeek-V3.2 | 128815.0000 | 2.2658 | 3.6758 | 0.3700 | 2.3648 | OK |
| Qwen4-35B-A3B |  |  |  |  |  | SKIPPED: ValueError |
| Gemma-3-12B-IT |  |  |  |  |  | SKIPPED: OSError |
| Aya-Expanse-8B |  |  |  |  |  | SKIPPED: OSError |
| Llama-3.3-70B-Instruct |  |  |  |  |  | SKIPPED: OSError |

## Why the skipped rows

- **Qwen4-35B-A3B** ships no standalone `tokenizer.json`; loading it needs
  `trust_remote_code=True`, i.e. executing code from the model repository.
  Not enabled silently. Re-run with `transformers.AutoTokenizer.from_pretrained(
  ..., trust_remote_code=True)` after an explicit decision to trust it.
- **Gemma-3-12B-IT, Aya-Expanse-8B, Llama-3.3-70B-Instruct** are gated on the
  Hugging Face Hub. Set `HF_TOKEN` in the environment and re-run; the audit
  records them as `SKIPPED: OSError` without a token.

## Reading the two measured rows

At ~1.65 premium gpt-oss-20b is close to the best 2026 frontier result
(Gemma 3/4 at 1.50) and better than o200k (1.653). DeepSeek-V3.2 at 2.36
costs about 43% more tokens on Urdu than gpt-oss. The best Urdu-trained
32K tokenizers reported in the literature reach fertility 1.11.
