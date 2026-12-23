# Glossary

- **Tokenizer**: the program that cuts text into pieces (tokens) and numbers them.
- **Token**: one piece of text, from a single byte up to a whole word.
- **Vocabulary size**: how many distinct tokens the tokenizer knows.
- **BPE (byte pair encoding)**: a tokenizer algorithm that starts from single characters and repeatedly merges the most common neighbouring pair.
- **Unigram**: a tokenizer algorithm that keeps the most probable pieces and prunes the rest down to a target size.
- **Byte level tokenizer**: one that first turns text into raw bytes, so every possible text can be represented and nothing is ever "unknown".
- **Fertility**: tokens divided by words. 1.2 means an average word costs 1.2 tokens.
- **Bytes per token**: text size in bytes divided by tokens. Higher is more compact.
- **OOV / `<unk>`**: "out of vocabulary", a token for text the tokenizer has never seen. With byte level encoding it should never appear.
- **Bits per byte (BPB)**: model loss rescaled to per byte of raw text, so two models with different tokenizers can be compared.
- **FLOPs**: floating point operations, a measure of compute. For training, roughly 6 times parameters times tokens.
- **Equal bytes budget**: every model sees the same amount of training text.
- **Equal FLOPs budget**: every model does the same amount of compute.
- **Seed**: the random number that fixes data order and initialization, so a run repeats exactly. Different seeds show how much results wobble by chance.
- **FLORES premium**: Urdu tokens divided by English tokens on the same parallel sentences. 1.0 would be parity.
- **Held out text**: text kept out of training, used only for evaluation.
- **Nastaliq**: the calligraphic style commonly used for Urdu.
