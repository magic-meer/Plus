# Submission package: UrduTok

**Open this first: `report/NLP_Doc_semester_project_Meher_059.pdf`** (the written report).
Everything else here is evidence for the report.

| What | Where |
|---|---|
| Report (PDF) | `report/NLP_Doc_semester_project_Meher_059.pdf` |
| Report source | `report/main.tex` (build with `latexmk -xelatex main.tex`; XeLaTeX is needed to shape Urdu text with the fonts in `report/fonts/`) |
| Tokenizer code and config | `src/urdutok/tokenizer/`, `configs/tokenizers.yaml` |
| Trained tokenizer files | `artifacts/tokenizers/<arm>/tokenizer.json` |
| Held out evaluation text | `artifacts/eval/urdu_heldout.txt` |
| Benchmark script (makes the tokenizer table) | `scripts/tokenizer_benchmark.py` |
| Tokenizer training script | `scripts/train_tokenizers.py` |
| Ablation records | `docs/results/` and `docs/ablation_results.md` |
| Frontier tokenizer comparison | `docs/tokenizer_audit.md` |
| Reproduction guide | `docs/REPRODUCE.md` |
| Roadmap (what is left) | `ROADMAP.md` |
| Demo (one minute) | `uv run python submission/demo_tokenize.py` |
| Tests | `uv run pytest -q` |
| Glossary | `submission/glossary.md` |
| Likely questions and answers | `submission/teacher_questions.md` |
| Data card | `submission/data_card.md` |
| Which file each number comes from | `submission/numbers_to_files.md` |

Pinned environment: `pyproject.toml` and `uv.lock`; install with `uv sync`.
The commit this package describes is tagged `v1.0.1-submission`.
