# Likely questions, honest answers

**Is your tokenizer better than existing ones?**
On token cost, yes for Urdu: at the same 32k vocabulary it needs about 8 percent fewer tokens per Urdu word than a multilingual tokenizer trained on the same data, and it beats GPT o200k on the demo sentences. On model quality, we cannot claim that: at equal compute the difference in bits per byte was smaller than the spread between seeds.

**Why is the Urdu arm so unstable?**
Two of three equal-bytes seeds hit a loss spike. We suspect mixed precision (fp16) instability on the T4, which is common for small models, but we did not confirm it. Until it is fixed, the Urdu equal-bytes mean is not a reliable point estimate.

**Is that not just one lucky seed?**
No, if anything the opposite: the unstable arm is the Urdu one. The multilingual arm was stable (spread 0.02), so the instability is a property of the runs, not of our measurement pipeline.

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
Yes: byte level encoding with a round trip test that covers emoji, the rupee sign, mixed script and diacritics, with a zero unknown-token rate.

**What is the real contribution?**
A reproducible Urdu tokenizer benchmark and the first controlled comparison we know of that holds vocabulary size fixed between an Urdu and a multilingual tokenizer, with an honest negative result on quality.

**What would you do with more compute?**
The 70M and 130M scales, more seeds, the stability fix, downstream tasks and human ratings. See ROADMAP.md.
