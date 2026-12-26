# Which file each number in the report comes from

| Number in the report | Value | Source file |
|---|---|---|
| Fertility and bytes per token per arm | 8.346, 1.266, 1.212, 1.192, 1.350 | `docs/tokenizer_benchmark.md` (made by `scripts/tokenizer_benchmark.py` from `artifacts/tokenizers` and `artifacts/eval/urdu_heldout.txt`) |
| Frontier Urdu premiums | 1.234, 1.50, 1.653, 2.400, 3.109, 3.183, 4.375 | `docs/tokenizer_audit.md` |
| Our measured premiums | gpt-oss 1.6527, DeepSeek V3.2 2.3648 | `docs/tokenizer_audit.md` |
| UrduLM and Markhor fertility | 1.11 and 1.16 | `docs/tokenizer_audit.md` (cited from arXiv 2601.17664 and ACL 2026.findings-aacl.114) |
| Validation BPB per seed, means, spreads | table in Section 7 | `docs/ablation_results.md` (made by `scripts/analyze_results.py` from `docs/results/v8/*.metrics.json`) |
| Paired differences and intervals (10,000 resamples, eight seeds) | -2.74 percent (-0.02863, -0.02323); -0.91 percent (-0.01457, -0.00122) | `docs/ablation_results.md` |
| Tokens per run and the 6.0 percent ratio | 7,028,736 vs 7,479,296 | `docs/results/v8/*.equal_bytes__s0.metrics.json` |
| Loss curves | figure | `report/figures/fig_training_curves.png` from `docs/results/v8/*.train_diagnostics.json` |
| Fertility and bytes charts | figures | `report/figures/fig_fertility.png`, `fig_bytes_per_token.png` |
| Demo sentence token counts | 5/7, 7/11, 6/7 | output of `submission/demo_tokenize.py` |
| Fast test count | 66 passed, 2 skipped | `submission/test_output.txt` |
| Corpus size and splits | 200,154 articles, 391 MB, 177,531 / 1,811 / 1,813 | `submission/data_card.md` |

Every other number in the report is a count of something visible in these files (for example the number of runs, 32, is the number of metric files in `docs/results/v8`).
