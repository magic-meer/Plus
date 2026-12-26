# Reproducing UrduTok

Every artifact in this project is rebuilt from pinned inputs. Commands assume the
repository root (`semesterProject/`) as the working directory.

## 1. Environment

```bash
uv sync
```

Python 3.11 with the pinned dependencies in `pyproject.toml` and `uv.lock`.
Training extras (`torch`, `transformers`, `datasets`) are only needed for the
model runs: `uv sync --extra train`. Nothing in the CPU test suite needs them.

## 2. Data

The pipeline is a library (`src/urdutok/data/`), not a CLI. Run the stages in
this order, configured by `configs/data.yaml`:

1. `ingest_wikipedia(out_dir, config="20231101.ur")` downloads a Wikipedia dump
   and writes `wikipedia-<lang>.jsonl` plus a SHA 256 manifest. The multilingual
   mixture also needs `20231101.en` and `20231101.hi`; `ingest_text_file(source,
   path, out_dir)` ingests CC-100 style plain text, one document per line.
2. `clean_docs(docs, NormalizePolicy(...))` applies the normalization policy
   (NFKC presentation form folding, yeh and kaf unification, diacritic removal,
   ZWNJ handling) and drops non Urdu documents below the configured ratio.
3. `dedup_documents(docs)` removes near duplicates with MinHash LSH across all
   sources at once, never per source.
4. `make_splits(docs, ratios, seed)` writes the train, valid and test pools.
5. `contamination_report(train, test)` reports shared 13 character n grams
   between train and test.

Put the FLORES devtest files under `data/raw/flores200/devtest/` (`urd_Arab` and
`eng_Latn` at minimum) for the premium metric. Raw text is never committed;
`data/` is gitignored.

## 3. Tokenizers

Specs live in `configs/tokenizers.yaml`:

The trainer reads plain text, one document per line, so first flatten the
processed JSONL. The multilingual arm trains on the interleaved Urdu, English
and Hindi mixture from `mix_multilingual`; every Urdu-only arm trains on the
Urdu corpus:

```bash
.venv/bin/python - <<'PY'
import json
from pathlib import Path
from urdutok.tokenizer.train import load_specs, mix_multilingual, train_tokenizer

def text_of(path):
    docs = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]
    return "\n".join(doc["text"] for doc in docs)

processed = Path("data/processed")
urdu = processed / "train.txt"
urdu.write_text(text_of(processed / "train.jsonl"), encoding="utf-8")
english = processed / "english.txt"
english.write_text(text_of("data/raw/wiki-en/wikipedia-en.jsonl"), encoding="utf-8")
hindi = processed / "hindi.txt"
hindi.write_text(text_of("data/raw/wiki-hi/wikipedia-hi.jsonl"), encoding="utf-8")
multilingual = mix_multilingual(urdu, {"en": english, "hi": hindi}, processed / "train_multilingual.txt")

for spec in load_specs(Path("configs/tokenizers.yaml")):
    corpus = multilingual if spec.corpus == "multilingual" else urdu
    path = train_tokenizer(spec, corpus, Path("data/tokenizers") / spec.name)
    print(spec.name, path)
PY
```

`mix_multilingual` keeps equal byte budgets per language. Tokenizer training is
deterministic.

## 4. Frontier audit

```bash
.venv/bin/python -m urdutok.tokenizer.audit \
  --config configs/frontier.yaml \
  --flores data/raw/flores200 \
  --out docs/tokenizer_audit.md
```

This needs network access and the model weights, so it is not part of the test
suite. Gated or broken models appear as `SKIPPED` rows with a reason.

## 5. Training grid

The compute gate in `docs/decision_gate.md` must pass first.

```bash
.venv/bin/python scripts/run_grid.py --dry-run
.venv/bin/python scripts/run_grid.py
```

`scripts/run_grid.py` expands `configs/grid.yaml`, resumes finished runs, and
writes `runs/<run_id>/metrics.json` with `git_sha`, `config_hash`, tokenizer
SHA 256, GPU name and wall time for every run. Use `--only RUN_ID` to run one
spec.

## 6. Figures

```bash
.venv/bin/python scripts/make_report_figures.py
```

Writes `fig_fertility.png`, `fig_bytes_per_token.png` and `fig_training_curves.png`
into `report/figures/` from `artifacts/tokenizers` and `docs/results/v8`.

## 7. Report

```bash
cd report
latexmk -xelatex main.tex
latexmk -c main.tex
cd ..
mv report/main.pdf report/NLP_Doc_semester_project_Meher_059.pdf
```

XeLaTeX is needed to shape the Urdu text with the fonts in `report/fonts/`.
The course naming rule has no `Project` kind, so the final PDF uses `Doc`.
`report/figures/` must be populated first.

## 8. Release manifest

```bash
.venv/bin/python - <<'PY'
from pathlib import Path
from urdutok.release import manifest

for path, digest in manifest(Path(".")).items():
    print(digest, path)
PY
```

`manifest` walks the tree in sorted order and skips `data/`, `runs/`,
`third_party/`, `.git` and `.venv` at the project root only. A nested directory
with one of those names, such as `src/urdutok/data/`, is hashed like any other
source directory. Other local directories (for example `__pycache__`) are still
hashed, so run it on a clean checkout.

## 9. Checks

```bash
bash scripts/check.sh
```
