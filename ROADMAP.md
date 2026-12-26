# Roadmap

What is still not done, what each remaining experiment would prove, the GPU time it needs, and the steps to a publishable paper.

## Not done (as of this file)

| Item | Why it is not done |
|---|---|
| 70M main model runs | Needs a longer GPU session; the 30M proxy grid was prioritized. |
| Unigram, 16k, 48k and byte arms as *model* arms in the ablation | Only the two H1 arms (32k Urdu and 32k multilingual) were trained as models so far. |
| Downstream tests (sentiment classification, UrBLiMP) | Not run yet; the eight-seed grid is now stable after the embedding initialization fix. |
| Frontier audit rows for gated models (Gemma, Aya, Llama) | The Hugging Face Hub requires a token for those weights. |
| Multilingual tokenizer in `artifacts/tokenizers` | Needs English and Hindi text; trained in the GPU notebook instead. |
| Per document loss records | Bootstrap is at the seed level because per document losses were not recorded. |
| Human ratings of generated Urdu text | Needs native speaker raters and a stable model. |

## What each remaining experiment would prove

1. **70M main model, H1 pair, 3 seeds.** Whether the 30M result (clear token-efficiency gain; equal-FLOPs BPB gain of 0.91 percent, below the pre-registered 1 percent bar) holds at 2.4 times the size. This is the single most important open run. Estimated 6 to 10 GPU hours on a T4.
2. **Per document loss logging and a document-level bootstrap on the 30M H1 pair.** The current interval resamples seeds only; document-level resampling would use the evaluation text directly.
3. **Downstream sentiment and UrBLiMP on a fixed checkpoint.** Whether tokenizer differences matter for a real task rather than only for language modeling loss. Estimated 1 to 2 GPU hours.
4. **Frontier audit completion (with an HF token).** Where our tokenizer sits against the current commercial tokenizers with one consistent method. Estimated 30 minutes.

## GPU time

The 32 run 30M proxy grid took one Kaggle T4 session including data preparation. A full 70M grid with 3 seeds and both budgets is roughly 4 times the compute per run, so about 10 hours, which fits one Kaggle week easily. The downstream runs add one to two hours.

## Steps to a publishable paper

1. **Finish the 70M runs** so the main claim rests on the pre-registered scale.
2. **Add a second scale** (130M) to show a trend instead of a single point.
3. **Downstream evaluation** with confidence intervals, not just BPB.
4. **A human evaluation** of generated Urdu, small but honest.
5. **Complete the frontier audit** so the comparison table is whole.
6. **Frame it as a low resource study.** The venue is a workshop on multilingual or low resource NLP (for example the LoResMT workshop at ACL), not a main track, because the compute is small.
7. **Release the artifacts**: the tokenizers (already committed), the run records, and the scripts.
