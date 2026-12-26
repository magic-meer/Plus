# Likely questions, honest answers

**Is your tokenizer better than existing ones?**
On token cost, yes for Urdu: at the same 32k vocabulary it needs 6.0 percent fewer tokens for the same text than a multilingual tokenizer trained on the same data (7.03M against 7.48M tokens at equal bytes), and it beats GPT o200k on the demo sentences. On model quality the gain is small: at equal compute the Urdu arm is 0.91 percent better in bits per byte, below our pre-registered 1 percent threshold, so we do not claim H2.

**Why did the first grid fail?**
Before the fix, two of the three Urdu seeds in the first grid hit a loss spike (BPB 2.3 to 2.8). The cause was a missing embedding initialization in the model code, not mixed precision. After fixing it, all eight seeds in both arms are stable and the Urdu arm is better on average under both budgets.

**Is that not just one lucky seed?**
No. With eight seeds the equal-bytes gain is 2.74 percent (interval excludes zero) and the equal-FLOPs gain is 0.91 percent (interval excludes zero, but below the 1 percent threshold). The multilingual arm is noisier across seeds than the Urdu arm (spread 0.0216 against 0.0145 at equal FLOPs).

**Why only 30M parameters?**
That is what fit the GPU time and the semester. The plan's main model is 70M; it is listed as not done in ROADMAP.md.

**Is bits per byte fair for comparing tokenizers?**
More fair than perplexity, because it divides by raw bytes. It is not perfectly neutral: a recent paper shows the two factors do not fully cancel [Tokenizers Myths, arXiv 2611.04215]. We report it together with token counts and byte counts so a reader can check.

**Why not just use a huge vocabulary?**
Embedding cost grows with vocabulary, and published work (DunbaaBERT) found that 96k did not beat 32k downstream for Urdu. Our own sweep also shows 32k to 48k buys little (1.21 to 1.19 tokens per word).

**Why is the premium below 1.0 for your tokenizer?**
Because the English baseline is out of distribution for an Urdu-only tokenizer, so the ratio flatters us. That is exactly why we do not use premium for the head-to-head comparison and say so in the report.

**Did you use CC-100?**
No. Earlier drafts said so and it was wrong. The corpus is Urdu Wikipedia plus English and Hindi Wikipedia samples for the multilingual arm, and FLORES-200 for evaluation.

**Is the tokenizer lossless?**
Yes, after normalization: byte level encoding with a round trip test that covers emoji, the rupee sign, mixed script and diacritics, with a zero unknown-token rate. The tokenizer's built-in normalizer removes diacritics, turns ZWNJ into a space and collapses repeated spaces, so lossless means lossless after that normalization.

**What is the real contribution?**
A reproducible Urdu tokenizer benchmark and the first controlled comparison we know of that holds vocabulary size fixed between an Urdu and a multilingual tokenizer, with an honest result: clear token efficiency and a small quality gain below our pre-registered 1 percent threshold.

**What would you do with more compute?**
The 70M and 130M scales, document-level loss records and more seeds, downstream tasks and human ratings. See ROADMAP.md.
