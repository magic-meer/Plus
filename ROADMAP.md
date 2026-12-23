# Roadmap

What is still not done, what each remaining experiment would prove, the GPU time it needs, and the steps to a publishable paper.

## Not done (as of this file)

| Item | Why it is not done |
|---|---|
| 70M main model runs | Needs a longer GPU session; the 30M proxy grid was prioritized. |
| Unigram, 16k, 48k and byte arms as *model* arms in the ablation | Only the two H1 arms (32k Urdu and 32k multilingual) were trained as models so far. |
| Downstream tests (sentiment classification, UrBLiMP) | They need a stable checkpoint; the Urdu arm is still unstable across seeds. |
| Frontier audit rows for gated models (Gemma, Aya, Llama) | The Hugging Face Hub requires a token for those weights. |
| Multilingual tokenizer in `artifacts/tokenizers` | Needs English and Hindi text; trained in the GPU notebook instead. |
| Explanation of the Urdu arm loss spikes | Observed on 2 of 3 seeds; suspected mixed precision instability, unconfirmed. |
| Human ratings of generated Urdu text | Needs native speaker raters and a stable model. |

## What each remaining experiment would prove

1. **70M main model, H1 pair, 3 seeds.** Whether the 30M conclusion (efficiency win, no quality win) holds at 2.4 times the size, or whether the tokenizer effect grows with scale. This is the single most important open run. Estimated 6 to 10 GPU hours on a T4.
2. **More seeds (5 or 6) on the 30M H1 pair.** Whether the Urdu arm's poor mean is real or one spike away from a tie. Estimated 1.5 GPU hours per extra seed pair.
3. **Lower precision stability test (bf16 or gradient clipping sweep).** Whether the Urdu arm's loss spikes disappear, which would make its mean meaningful. Estimated 1 GPU hour.
4. **Downstream sentiment and UrBLiMP on a fixed checkpoint.** Whether tokenizer differences matter for a real task rather than only for language modeling loss. Estimated 1 to 2 GPU hours.
5. **Frontier audit completion (with an HF token).** Where our tokenizer sits against the current commercial tokenizers with one consistent method. Estimated 30 minutes.

## GPU time

The 12 run proxy grid took about 2.5 hours of one T4 including data preparation. A full 70M grid with 3 seeds and both budgets is roughly 4 times that, so about 10 hours, which fits one Kaggle week easily. The downstream runs add one to two hours.

## Steps to a publishable paper

1. **Finish the 70M runs and the stability fix** so the main claim rests on a mean over seeds, not one run.
2. **Add a second scale** (130M) to show a trend instead of a single point.
3. **Downstream evaluation** with confidence intervals, not just BPB.
4. **A human evaluation** of generated Urdu, small but honest.
5. **Complete the frontier audit** so the comparison table is whole.
6. **Frame it as a low resource study.** The venue is a workshop on multilingual or low resource NLP (for example the LoResMT workshop at ACL), not a main track, because the compute is small.
7. **Release the artifacts**: the tokenizers (already committed), the run records, and the scripts.
