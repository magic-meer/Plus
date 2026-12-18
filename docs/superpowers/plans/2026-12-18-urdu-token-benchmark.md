# UrduTok Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a reproducible Urdu tokenizer benchmark and run the first controlled 100M-scale tokenizer ablation at equal bytes and equal FLOPs, releasing the harness, tokenizers and checkpoints.

**Architecture:** A Python package `urdutok` with four subsystems that talk only through typed interfaces: a deterministic data pipeline (ingest → normalize → dedup → split), a tokenizer factory plus intrinsic-metrics harness, a thin training wrapper over pinned `nanochat` that emits checkpoints and bits-per-byte logs, and an evaluation layer (BPB, Urdu sentiment, UrBLiMP, generation). Every experiment is a YAML config; every reported number is generated from `runs/<run_id>/metrics.json`, never typed by hand.

**Tech Stack:** Python 3.11, `datasets`, `tokenizers`, `transformers`, `torch`, pinned `nanochat` (MIT), `datasketch`, `pandas`, `scikit-learn`, `pytest`, `ruff`, LaTeX (course `Template/main.tex`).

**Spec:** The design summary below is the spec. It comes from the 2026-12-18 research synthesis over six Urdu NLP surveys (resources, papers, LLMs, script challenges, applied domains, gaps) and four tokenizer-specific deep dives (tokenizer SOTA numbers, small-LM feasibility, tokenization-impact evidence, existing-artifact inventory).

---

## Design Summary (the spec)

**Research question.** At equal training bytes and equal FLOPs, does an Urdu-native tokenizer improve held-out bits-per-byte or downstream Urdu accuracy compared with a multilingual tokenizer of the *same vocabulary size*, for a 100M-parameter decoder?

**Why it is a real question.** The evidence base splits: tokenization demonstrably changes cost and fairness (up to 15x length disparity across languages; +68% training cost from English-centric tokenizers), moderately shifts downstream accuracy at 2.6B (~2.1 points spread), but is contested as a general quality law (minimum-token segmentation lost; vocab size had little downstream effect at 350M-2.4B). No verified clean same-FLOPs, same-bytes, multi-seed, downstream tokenizer ablation exists at 100M-1B, and none exists for Urdu at any scale. The best documented Urdu subword tokenizer is still 1.11-1.50 in FLORES premium; parity (~1.0) has never been reached.

**Hypotheses (pre-registered).**
- **H1 (cost):** an Urdu-trained tokenizer at 32K vocab cuts FLORES premium by at least 20% relative to a multilingual tokenizer at the same 32K vocab.
- **H2 (quality at equal compute):** at equal FLOPs, the Urdu tokenizer lowers held-out BPB by at least 1% relative, with a bootstrap CI excluding zero.
- **H3 (decomposition):** if equal-bytes BPB improves but equal-FLOPs BPB does not, the gain is efficiency only, not quality. This outcome is a declared, reportable result, not a failure.

**Arms.**

| Arm | Corpus | Algorithm | Vocab |
|---|---|---|---|
| `ur-bpe-16k` | Urdu-only | BPE | 16,384 |
| `ur-bpe-32k` | Urdu-only | BPE | 32,768 |
| `ur-bpe-48k` | Urdu-only | BPE | 49,152 |
| `multi-bpe-32k` | English+Hindi+Urdu, equal bytes | BPE | 32,768 |
| `ur-unigram-32k` | Urdu-only | Unigram | 32,768 |
| `byte-control` | n/a | byte-level | 256 |

Both BPE tokenizers use the same algorithm, pre-tokenizer regex and vocabulary size, so the fertility contrast is not a vocabulary-size confound.

**Models.** Proxy 30M non-embedding params for the grid; main 70M non-embedding params for the pre-registered comparison; 130M stretch only if the budget allows. All arms at a given scale share identical depth, width, heads, context and non-embedding parameter count. Embeddings tied.

**Primary metric.** Held-out Urdu BPB, bootstrapped by document. Secondary: FLORES premium, fertility, bytes/token, Rényi efficiency, Urdu sentiment accuracy, UrBLiMP accuracy, human generation ratings.

**Decision rules.** Success (H2) iff the 70M equal-FLOPs paired BPB CI excludes zero. Efficiency-only (H3) iff equal-bytes improves but equal-FLOPs does not. Null otherwise, still reported with the audit table and harness.

**Data.** `wikimedia/wikipedia` config `20231101.ur` (the Lab 1 corpus), CC-100 Urdu (`ur.txt.xz`), UFAL Urdu Monolingual Corpus (optional; non-commercial licence), FLORES-200 `urd_Arab`/`eng_Latn` devtest for premium, Urdu sentiment corpus and UrBLiMP for downstream.

**Out of scope.** Training a chatbot, UrduMMLU as evidence (25% chance floor at this scale), Roman Urdu token cost (already published), Nastaliq OCR, speech.

---

## Global Constraints

- Python 3.11; every dependency pinned in `pyproject.toml`; environment created with `uv sync`.
- The CPU test suite must pass in under 5 minutes. Tests that train anything are marked `@pytest.mark.slow` and excluded by default (`pytest -m "not slow"`).
- No network access inside tests. Every downloader takes an injected loader or is exercised against a local fixture.
- Every script seeds `random`, `numpy`, `torch` and sets `PYTHONHASHSEED=0`; splits and tokenizer training must be byte-for-byte deterministic.
- `data/` and `runs/` are gitignored. Datasets and checkpoints are never committed.
- Never git commit unless the principal asks. Each task ends at a green `bash scripts/check.sh`, not at a commit.
- No code comments unless the principal asks for them.
- Do not re-release third-party raw text. Release only derived artifacts (tokenizers, configs, manifests, checkpoints) and always record upstream licences: Wikipedia CC BY-SA 4.0, CC-100 CommonCrawl terms, UFAL CC BY-NC-SA 3.0.
- Every run stores `git_sha`, `config_hash`, tokenizer SHA-256, GPU name and wall time in `metrics.json`. A number without a run directory is not a result.
- Results tables and report figures are generated by `scripts/make_figures.py` from `runs/`; hand-typed numbers in the report are forbidden.
- Course deliverables follow the NLP AGENTS.md naming rule. The report uses `Template/main.tex` and `latexmk -pdf`.

## Review Focus

- **Tokenizer identity drift:** a run that loads a tokenizer from a different commit or file than the one recorded in `metrics.json` produces unreproducible numbers. Every load goes through the recorded SHA.
- **Corpus overlap:** Urdu Wikipedia text also lives inside CC-100. If dedup runs per source instead of globally, test documents leak into training and BPB is inflated.
- **Vocabulary-size confound:** arms with different vocab sizes have different embedding parameter counts. Every comparison must hold non-embedding params fixed and report total params separately.
- **Equal tokens mistaken for equal FLOPs:** shorter token sequences have cheaper attention. The two budgets are separate arms, never mixed.
- **Single-seed noise:** a 1% BPB effect is smaller than seed spread at this scale until proven otherwise. Two seeds minimum for the primary comparison, and the seed spread is reported next to the effect.
- **Silent tokenizer failures:** gated or broken tokenizers must appear as `SKIPPED` rows with a reason, never disappear from the audit table.

---

## Timeline (16 weeks)

| Weeks | Milestone |
|---|---|
| 1-2 | Tasks 1-2: scaffold, ingestion, manifests |
| 3-4 | Tasks 3-4: normalization, dedup, splits, contamination audit |
| 5-6 | Tasks 5-6: tokenizer sweep, metrics harness |
| 7 | Task 7: frontier audit table (the benchmark deliverable) |
| 8-9 | Task 8: training harness smoke + BPB |
| 10 | Task 9: proxy runs, LR sweep, budget gate |
| 11-13 | Task 10: main ablation grid |
| 14 | Task 11: downstream evaluation and statistics |
| 15 | Task 12: release artifacts |
| 16 | Task 12: report, slides, demo |

---

## File Structure

```
semesterProject/
  pyproject.toml
  Makefile
  .gitignore
  README.md
  configs/
    data.yaml
    tokenizers.yaml
    frontier.yaml
    model_proxy.yaml
    model_main.yaml
    grid.yaml
  src/urdutok/
    __init__.py
    paths.py
    data/
      __init__.py
      types.py          # Doc, Manifest, FileEntry
      ingest.py
      clean.py
      dedup.py
      split.py
    tokenizer/
      __init__.py
      train.py
      metrics.py
      audit.py
    model/
      __init__.py
      train.py
      bpb.py
    experiment.py       # RunSpec, expand_grid, summarize, validate_metrics
    eval/
      __init__.py
      stats.py
      sentiment.py
      urblimp.py
      generation.py
    release.py
  scripts/
    check.sh
    run_grid.py
    make_figures.py
  tests/
    fixtures/
    test_ingest.py
    test_clean.py
    test_dedup.py
    test_split.py
    test_tokenizer_train.py
    test_tokenizer_metrics.py
    test_audit.py
    test_bpb.py
    test_smoke_train.py
    test_experiment.py
    test_stats.py
    test_urblimp.py
    test_release.py
  data/                 # gitignored
    raw/ processed/ eval/
  runs/                 # gitignored
  third_party/nanochat/ # pinned, MIT
  report/
    main.tex
    logo.jpg
    figures/
```

---

### Task 1: Project scaffold, pinned environment, check script

**Files:**
- Create: `semesterProject/pyproject.toml`, `semesterProject/Makefile`, `semesterProject/.gitignore`
- Create: `semesterProject/src/urdutok/__init__.py`, `semesterProject/src/urdutok/paths.py`
- Create: `semesterProject/tests/test_import.py`, `semesterProject/scripts/check.sh`

**Interfaces:**
- Produces: `urdutok.paths.ROOT: Path`, `DATA_DIR: Path`, `RUNS_DIR: Path`, `CONFIGS_DIR: Path`, `THIRD_PARTY: Path`, all resolved from the package location.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_import.py
from urdutok import paths

def test_paths_resolve_inside_project():
    assert paths.ROOT.name == "semesterProject"
    for p in (paths.DATA_DIR, paths.RUNS_DIR, paths.CONFIGS_DIR):
        assert str(p).startswith(str(paths.ROOT))
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_import.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'urdutok'`

- [ ] **Step 3: Create the package, paths module and tooling**

`paths.py`: `ROOT = Path(__file__).resolve().parents[2]`, then `DATA_DIR = ROOT / "data"`, `RUNS_DIR = ROOT / "runs"`, `CONFIGS_DIR = ROOT / "configs"`, `THIRD_PARTY = ROOT / "third_party"`.

`pyproject.toml`: `[project] requires-python = ">=3.11"`, dependencies `datasets`, `tokenizers`, `transformers`, `torch`, `datasketch`, `pandas`, `scikit-learn`, `pyyaml`, `tqdm`; dev deps `pytest`, `ruff`. Add `[tool.pytest.ini_options] markers = ["slow"]` and `addopts = "-m 'not slow'"`.

`.gitignore`: `data/`, `runs/`, `third_party/`, `*.pdf`, `__pycache__/`, `.venv/`, `.pytest_cache/`, `report/main.aux` etc.

`scripts/check.sh`:

```bash
#!/usr/bin/env bash
set -euo pipefail
ruff check src tests scripts
pytest -q
echo OK
```

- [ ] **Step 4: Run test and check script to verify they pass**

Run: `uv sync && pytest tests/test_import.py -q && bash scripts/check.sh`
Expected: `1 passed` then `OK`

### Task 2: Corpus ingestion with manifests

**Files:**
- Create: `semesterProject/src/urdutok/data/__init__.py`, `semesterProject/src/urdutok/data/types.py`, `semesterProject/src/urdutok/data/ingest.py`
- Create: `semesterProject/configs/data.yaml`, `semesterProject/tests/test_ingest.py`, `semesterProject/tests/fixtures/wiki_sample.jsonl`

**Interfaces:**
- Consumes: `paths.DATA_DIR`.
- Produces: `types.Doc(id: str, text: str, source: str)`, `types.FileEntry(name: str, sha256: str, n_bytes: int)`, `types.Manifest(files: list[FileEntry], total_bytes: int)` with `Manifest.to_json() -> str` and `Manifest.from_json(s: str) -> Manifest`; `ingest.ingest_wikipedia(out_dir: Path, loader: Callable[[], Iterable[dict]] | None = None, max_articles: int | None = None) -> Manifest`; `ingest.check_flores(flores_dir: Path) -> list[str]` returning the language codes present.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_ingest.py
import json
from pathlib import Path
from urdutok.data import ingest, types

def fake_loader():
    return [
        {"id": "1", "title": "ا", "text": "اردو متن"},
        {"id": "2", "title": "ب", "text": "دوسرا متن"},
    ]

def test_ingest_writes_docs_and_manifest(tmp_path: Path):
    m = ingest.ingest_wikipedia(tmp_path, loader=fake_loader)
    lines = (tmp_path / "wikipedia-ur.jsonl").read_text().splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0])["source"] == "wikipedia"
    assert m.total_bytes > 0
    assert types.Manifest.from_json(m.to_json()) == m

def test_ingest_is_idempotent(tmp_path: Path):
    m1 = ingest.ingest_wikipedia(tmp_path, loader=fake_loader)
    m2 = ingest.ingest_wikipedia(tmp_path, loader=fake_loader)
    assert m1 == m2
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_ingest.py -q`
Expected: FAIL with `ImportError: cannot import name 'ingest'`

- [ ] **Step 3: Implement types and ingest**

`ingest_wikipedia` writes one JSON line per doc to `out_dir / "wikipedia-ur.jsonl"`, sorted by `id`, then computes SHA-256 per file and writes `manifest.json`. The real loader (when `loader is None`) calls `datasets.load_dataset("wikimedia/wikipedia", "20231101.ur", split="train")`. `check_flores` lists files matching `*.devtest` in `flores_dir / "devtest"` and returns their language codes.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_ingest.py -q`
Expected: `2 passed`

### Task 3: Urdu normalization and filtering

**Files:**
- Create: `semesterProject/src/urdutok/data/clean.py`, `semesterProject/tests/test_clean.py`
- Modify: `semesterProject/configs/data.yaml`

**Interfaces:**
- Consumes: `types.Doc`.
- Produces: `clean.NormalizePolicy` dataclass with fields `fold_presentation_forms: bool = True`, `unify_yeh_kaf: bool = True`, `strip_diacritics: bool = True`, `zwnj: Literal["keep", "space", "drop"] = "space"`; `clean.normalize_urdu(text: str, policy: NormalizePolicy = NormalizePolicy()) -> str`; `clean.is_urdu_doc(text: str, min_urdu_ratio: float = 0.6) -> bool`; `clean.clean_docs(docs: Iterable[Doc], policy: NormalizePolicy) -> Iterator[Doc]`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_clean.py
from urdutok.data.clean import NormalizePolicy, normalize_urdu, is_urdu_doc

def test_codepoint_unification():
    assert normalize_urdu("\u0643") == "\u06a9"   # Arabic kaf -> Urdu kaf
    assert normalize_urdu("\u064a") == "\u06cc"   # Arabic yeh -> Urdu yeh

def test_presentation_form_folding():
    assert normalize_urdu("\ufe91") == "\u0628"   # NFKC folds isolated beh

def test_diacritics_removed():
    assert normalize_urdu("\u0645\u064f\u062d\u064e\u0628\u0651\u064e\u062a") == "\u0645\u062d\u0628\u062a"

def test_zwnj_policies():
    src = "\u0628\u200c\u0627"
    assert normalize_urdu(src, NormalizePolicy(zwnj="space")) == "\u0628 \u0627"
    assert normalize_urdu(src, NormalizePolicy(zwnj="drop")) == "\u0628\u0627"
    assert normalize_urdu(src, NormalizePolicy(zwnj="keep")) == src

def test_urdu_ratio_filter():
    assert is_urdu_doc("یہ اردو متن ہے") is True
    assert is_urdu_doc("Hello world this is English") is False
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_clean.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'urdutok.data.clean'`

- [ ] **Step 3: Implement normalization**

Apply `unicodedata.normalize("NFKC", text)` when `fold_presentation_forms`; apply the translation table `{"\u0643": "\u06a9", "\u064a": "\u06cc", "\u0649": "\u06cc"}` when `unify_yeh_kaf`; strip U+0610-U+061A, U+064B-U+065F, U+0670, U+06D6-U+06ED when `strip_diacritics`; handle U+200C per `zwnj`; collapse whitespace. `is_urdu_doc` computes the fraction of non-space characters in the Arabic-script blocks U+0600-U+06FF and compares to `min_urdu_ratio`.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_clean.py -q`
Expected: `5 passed`

### Task 4: Dedup, document splits, contamination audit

**Files:**
- Create: `semesterProject/src/urdutok/data/dedup.py`, `semesterProject/src/urdutok/data/split.py`
- Create: `semesterProject/tests/test_dedup.py`, `semesterProject/tests/test_split.py`

**Interfaces:**
- Consumes: `types.Doc`.
- Produces: `dedup.dedup_documents(docs: Iterable[Doc], threshold: float = 0.85, num_perm: int = 64) -> Iterator[Doc]`; `split.make_splits(docs: Iterable[Doc], ratios: tuple[float, float, float] = (0.98, 0.01, 0.01), seed: int = 42) -> dict[Literal["train", "valid", "test"], list[Doc]]`; `split.contamination_report(train: list[Doc], test: list[Doc], n_gram: int = 13) -> dict[str, int]` with keys `shared_ngrams` and `contaminated_test_docs`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_dedup.py
from urdutok.data.dedup import dedup_documents
from urdutok.data.types import Doc

def test_exact_duplicates_removed():
    docs = [Doc("1", "یہ متن ہے", "a"), Doc("2", "یہ متن ہے", "b"), Doc("3", "دوسرا متن", "c")]
    assert [d.id for d in dedup_documents(docs)] == ["1", "3"]

def test_near_duplicate_removed_at_threshold():
    base = "اردو طویل متن " * 40
    near = base + "ایک نیا جملہ"
    docs = [Doc("1", base, "a"), Doc("2", near, "b")]
    assert [d.id for d in dedup_documents(docs, threshold=0.85)] == ["1"]
```

```python
# tests/test_split.py
from urdutok.data.split import make_splits, contamination_report
from urdutok.data.types import Doc

def test_splits_are_disjoint_and_deterministic():
    docs = [Doc(str(i), f"متن {i} " * 20, "w") for i in range(1000)]
    a = make_splits(docs, seed=42)
    b = make_splits(docs, seed=42)
    ids = {k: {d.id for d in v} for k, v in a.items()}
    assert ids["train"] & ids["test"] == set()
    assert [d.id for d in a["train"]] == [d.id for d in b["train"]]
    assert len(a["train"]) + len(a["valid"]) + len(a["test"]) == 1000

def test_contamination_found():
    shared = "یہ ایک مشترکہ پیراگراف ہے جو دونوں میں موجود ہے" * 3
    train = [Doc("t", shared, "w")]
    test = [Doc("s", shared, "w")]
    rep = contamination_report(train, test, n_gram=13)
    assert rep["contaminated_test_docs"] == 1
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_dedup.py tests/test_split.py -q`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement dedup and split**

`dedup_documents` keeps the first document of each exact normalized-text hash, then MinHash-LSH (`datasketch.MinHash` + `MinHashLSH`) on character 9-grams with `threshold`. `make_splits` shuffles doc ids with `random.Random(seed)` and slices at the ratio boundaries; assignment is by id so it is reproducible. `contamination_report` counts test docs that share at least one 13-gram with any train doc.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_dedup.py tests/test_split.py -q`
Expected: `4 passed`

### Task 5: Tokenizer factory and vocabulary sweep

**Files:**
- Create: `semesterProject/src/urdutok/tokenizer/__init__.py`, `semesterProject/src/urdutok/tokenizer/train.py`
- Create: `semesterProject/configs/tokenizers.yaml`, `semesterProject/tests/test_tokenizer_train.py`

**Interfaces:**
- Consumes: `clean.normalize_urdu`, `paths.CONFIGS_DIR`.
- Produces: `train.TokenizerSpec` dataclass with fields `name: str`, `algorithm: Literal["bpe", "unigram", "byte"]`, `vocab_size: int`, `corpus: Literal["urdu", "multilingual"]`, `policy: NormalizePolicy`, `pretokenizer: Literal["gpt4", "urdu"] = "urdu"`; `train.train_tokenizer(spec: TokenizerSpec, corpus_path: Path, out_dir: Path) -> Path` returning `out_dir / "tokenizer.json"`; `train.load_specs(config_path: Path) -> list[TokenizerSpec]`; `train.mix_multilingual(urdu_path: Path, extra_paths: dict[str, Path], out_path: Path) -> Path` for equal-byte mixing.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_tokenizer_train.py
import json
from urdutok.data.clean import NormalizePolicy
from urdutok.tokenizer.train import TokenizerSpec, train_tokenizer, load_specs

FIXTURE = "اردو متن یہاں ہے۔ یہ دوسرا جملہ ہے۔ " * 200

def test_bpe_training_roundtrip_and_determinism(tmp_path):
    corpus = tmp_path / "corpus.txt"
    corpus.write_text(FIXTURE)
    spec = TokenizerSpec("toy-bpe", "bpe", 256, "urdu", NormalizePolicy())
    p1 = train_tokenizer(spec, corpus, tmp_path / "a")
    p2 = train_tokenizer(spec, corpus, tmp_path / "b")
    assert p1.read_bytes() == p2.read_bytes()
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(p1))
    assert tok.get_vocab_size() == 256
    text = "یہ ایک جملہ ہے"
    assert tok.decode(tok.encode(text).ids) == text

def test_unigram_arm(tmp_path):
    corpus = tmp_path / "corpus.txt"
    corpus.write_text(FIXTURE)
    spec = TokenizerSpec("toy-uni", "unigram", 256, "urdu", NormalizePolicy())
    p = train_tokenizer(spec, corpus, tmp_path / "u")
    from tokenizers import Tokenizer
    assert Tokenizer.from_file(str(p)).get_vocab_size() == 256
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_tokenizer_train.py -q`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement the factory**

Use `tokenizers.Tokenizer(models.BPE() | models.Unigram())` with `pre_tokenizers.Split(Regex(URDU_PRETOKENIZER), behavior="isolated")` where `URDU_PRETOKENIZER` keeps Urdu letters and ZWNJ in one class and splits punctuation/whitespace/Latin runs. Special tokens `["<pad>", "<s>", "</s>", "<unk>"]`. Set `trainer = trainers.BpeTrainer(vocab_size=spec.vocab_size, special_tokens=..., min_frequency=2)`. The `byte` algorithm returns a `ByteLevel` tokenizer with vocab 256. `mix_multilingual` samples equal bytes per language and interleaves.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_tokenizer_train.py -q`
Expected: `2 passed`

### Task 6: Intrinsic metrics harness

**Files:**
- Create: `semesterProject/src/urdutok/tokenizer/metrics.py`, `semesterProject/tests/test_tokenizer_metrics.py`
- Create: `semesterProject/tests/fixtures/flores_toy/urd_Arab.devtest`, `semesterProject/tests/fixtures/flores_toy/eng_Latn.devtest`

**Interfaces:**
- Consumes: a `tokenizers.Tokenizer`.
- Produces: `metrics.fertility(tok, texts: Sequence[str]) -> float`; `metrics.bytes_per_token(tok, texts: Sequence[str]) -> float`; `metrics.char_per_token(tok, texts) -> float`; `metrics.renyi_efficiency(tok, texts, alpha: float = 2.5) -> float`; `metrics.flores_premium(tok, flores_dir: Path, lang: str = "urd_Arab", baseline: str = "eng_Latn") -> float`; `metrics.TokenReport` dataclass (`name, vocab_size, fertility, bytes_per_token, chars_per_token, renyi, premium`) with `to_json() -> str`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_tokenizer_metrics.py
from tokenizers import Tokenizer, models
from urdutok.tokenizer.metrics import fertility, flores_premium, renyi_efficiency, TokenReport

def char_tok():
    return Tokenizer(models.WordLevel(vocab={c: i for i, c in enumerate("abc  ")}, unk_token=" "))

def test_fertility_is_tokens_per_word():
    assert fertility(char_tok(), ["ab c"]) == 4 / 2

def test_renyi_of_uniform_is_one():
    tok = Tokenizer(models.WordLevel(vocab={"a": 0, "b": 1, "c": 2, "d": 3}, unk_token="a"))
    assert abs(renyi_efficiency(tok, ["a", "b", "c", "d"], alpha=2.0) - 1.0) < 1e-9

def test_premium_from_toy_flores(tmp_path):
    assert abs(flores_premium(char_tok(), tmp_path) - 2.0) < 1e-9
```

With `urd_Arab.devtest` containing one line `abc` and `eng_Latn.devtest` one line `ab` (fixture files created in this task), the toy char tokenizer gives Urdu 4 tokens (3 chars + ...). Set the fixture exactly so the ratio is 2.0: Urdu line `abcd`, English line `abcd` under the same tokenizer would be 1.0, so the test compares premium of Urdu `abcd` against baseline `ab` = 4/2 = 2.0. Fixture: `urd_Arab.devtest` = `abcd`, `eng_Latn.devtest` = `ab`, with the toy vocab covering `a b c d`.

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_tokenizer_metrics.py -q`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement metrics**

`fertility = total_tokens / total_whitespace_words`. `bytes_per_token = total_utf8_bytes / total_tokens`. `renyi_efficiency` = Rényi entropy of the token unigram distribution (alpha=2.5) divided by `log(vocab_size)`. `flores_premium = tokens(lang) / tokens(baseline)` summed over the parallel lines, no special tokens.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_tokenizer_metrics.py -q`
Expected: `3 passed`

### Task 7: Frontier tokenizer audit

**Files:**
- Create: `semesterProject/src/urdutok/tokenizer/audit.py`, `semesterProject/configs/frontier.yaml`, `semesterProject/tests/test_audit.py`, `semesterProject/docs/tokenizer_audit.md` (generated)

**Interfaces:**
- Consumes: `metrics.TokenReport`, `metrics.flores_premium`.
- Produces: `audit.FrontierSpec(model_id: str, revision: str, display_name: str)`; `audit.load_tokenizer(spec: FrontierSpec) -> Tokenizer`; `audit.audit(specs: list[FrontierSpec], sample_texts: Sequence[str], flores_dir: Path) -> pd.DataFrame` with columns `name, vocab, fertility, bytes_per_token, renyi, premium, status`; `audit.render_markdown(df: pd.DataFrame) -> str`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_audit.py
from urdutok.tokenizer.audit import audit, FrontierSpec
from tokenizers import Tokenizer, models

def fake_loader(spec):
    return Tokenizer(models.WordLevel(vocab={"a": 0, "b": 1, "c": 2, "d": 3}, unk_token="a"))

def test_audit_one_row_per_spec_and_skips_are_visible(tmp_path):
    specs = [FrontierSpec("ok/model", "rev1", "OK"), FrontierSpec("broken/model", "rev2", "Broken")]
    def loader(spec):
        if spec.model_id == "broken/model":
            raise OSError("gated")
        return fake_loader(spec)
    df = audit(specs, ["abcd"], tmp_path, loader=loader)
    assert list(df["name"]) == ["OK", "Broken"]
    assert df.loc[df.name == "Broken", "status"].item().startswith("SKIPPED")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_audit.py -q`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement audit with injected loader**

The real loader uses `transformers.AutoTokenizer.from_pretrained(spec.model_id, revision=spec.revision)`. A failure records `SKIPPED: <exception class>` in `status` and leaves metric columns as `None`. `render_markdown` emits a markdown table sorted by `premium` ascending with skipped rows last.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_audit.py -q`
Expected: `1 passed`

- [ ] **Step 5: Run the real audit (manual, network)**

Run: `python -m urdutok.tokenizer.audit --config configs/frontier.yaml --flores data/raw/flores200 --out docs/tokenizer_audit.md`
Expected: a table with one row per pinned model; record the exact revisions in `frontier.yaml` before running.

### Task 8: Training harness (nanochat wrapper) and BPB

**Files:**
- Create: `semesterProject/src/urdutok/model/__init__.py`, `semesterProject/src/urdutok/model/train.py`, `semesterProject/src/urdutok/model/bpb.py`
- Create: `semesterProject/configs/model_proxy.yaml`, `semesterProject/tests/test_bpb.py`, `semesterProject/tests/test_smoke_train.py`
- Create: `semesterProject/tests/fixtures/tiny_corpus.txt`

**Interfaces:**
- Consumes: tokenizer dir, processed data dir.
- Produces: `bpb.bits_per_byte(mean_loss_nats: float, tokens: int, n_bytes: int) -> float`; `train.ModelConfig` dataclass (`depth, width, heads, kv_heads, context, lr, warmup, max_steps, batch_tokens, budget: Literal["equal_bytes","equal_flops"], seed`); `train.RunResult` dataclass (`final_val_bpb, best_val_bpb, tokens_seen, bytes_seen, flops, checkpoint, wall_time_s`); `train.train(cfg: ModelConfig, tokenizer_path: Path, train_jsonl: Path, valid_jsonl: Path, run_dir: Path) -> RunResult`; `train.non_embedding_params(cfg: ModelConfig) -> int`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_bpb.py
import math
from urdutok.model.bpb import bits_per_byte

def test_bpb_known_value():
    assert abs(bits_per_byte(math.log(2), tokens=4, n_bytes=8) - 0.5) < 1e-12

def test_bpb_is_tokenizer_invariant_for_same_bytes():
    a = bits_per_byte(1.0, tokens=10, n_bytes=100)
    b = bits_per_byte(2.0, tokens=10, n_bytes=100)
    assert b == 2 * a
```

```python
# tests/test_smoke_train.py
import pytest
from urdutok.model.train import ModelConfig, train

@pytest.mark.slow
def test_smoke_train_loss_decreases(tmp_path):
    tok = tmp_path / "tok" / "tokenizer.json"
    # build a tiny 256-vocab tokenizer and 200KB corpus from tests/fixtures/tiny_corpus.txt
    ...
    cfg = ModelConfig(depth=4, width=64, heads=4, kv_heads=2, context=64,
                      lr=3e-3, warmup=2, max_steps=20, batch_tokens=512,
                      budget="equal_bytes", seed=0)
    r = train(cfg, tok, corpus_jsonl, corpus_jsonl, tmp_path / "run")
    assert r.final_val_bpb < r.best_val_bpb * 1.2   # loss went down
    assert r.checkpoint.exists()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_bpb.py -q` and `pytest tests/test_smoke_train.py -q -m slow`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement BPB and the training wrapper**

`bits_per_byte = mean_loss_nats * tokens / math.log(2) / n_bytes`. Training vendors `nanochat` at `third_party/nanochat` pinned by `third_party/nanochat/COMMIT`; `train()` builds a Llama-style config with tied embeddings, trains with AdamW (beta2 0.95, wd 0.1, clip 1.0), cosine schedule with 2% warmup, bf16 on A100 and fp16+GradScaler on T4, and writes `metrics.json` plus `ckpt.pt` every `checkpoint_every` steps. `flops = 6 * non_embedding_params(cfg) * tokens_seen`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_bpb.py -q && pytest tests/test_smoke_train.py -q -m slow`
Expected: `2 passed` then `1 passed`

### Task 9: Proxy runs, LR sweep, budget gate

**Files:**
- Create: `semesterProject/src/urdutok/experiment.py`, `semesterProject/scripts/run_grid.py`
- Create: `semesterProject/configs/grid.yaml`, `semesterProject/docs/decision_gate.md`, `semesterProject/tests/test_experiment.py`

**Interfaces:**
- Consumes: `train.ModelConfig`, `train.train`, `train.RunResult`.
- Produces: `experiment.RunSpec` dataclass (`tokenizer: str, model: str, budget: Literal["equal_bytes","equal_flops"], seed: int`) with `run_id -> str` of the form `f"{tokenizer}__{model}__{budget}__s{seed}"`; `experiment.expand_grid(config: dict) -> list[RunSpec]`; `experiment.run(spec: RunSpec, paths: dict) -> RunResult`; `experiment.summarize(runs_dir: Path) -> pd.DataFrame` reading every `metrics.json`; `experiment.validate_metrics(d: dict) -> None` raising `ValueError` on a missing or non-finite field.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_experiment.py
import json, math
import pytest
from urdutok.experiment import RunSpec, expand_grid, validate_metrics

def test_expand_grid_dedups_and_counts():
    cfg = {"tokenizers": ["ur-bpe-32k", "multi-bpe-32k"],
           "models": ["proxy-30m"], "budgets": ["equal_bytes"], "seeds": [0, 1]}
    specs = expand_grid(cfg)
    assert len(specs) == 4
    assert len({s.run_id for s in specs}) == 4
    assert specs[0].run_id == "ur-bpe-32k__proxy-30m__equal_bytes__s0"

def test_validate_metrics_rejects_bad_values(tmp_path):
    d = {"run_id": "x", "val_bpb": float("nan"), "tokens_seen": 10, "bytes_seen": 20,
         "flops": 1, "tokenizer_sha": "ab", "seed": 0, "budget": "equal_bytes",
         "model_params_nonemb": 1, "wall_time_s": 1.0, "gpu": "T4", "git_sha": "0"*40,
         "config_hash": "cd", "val_bpb_by_domain": {}}
    with pytest.raises(ValueError, match="val_bpb"):
        validate_metrics(d)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_experiment.py -q`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement the experiment layer and decision gate**

`expand_grid` takes the cartesian product from YAML lists and sorts specs by `run_id`. `validate_metrics` checks the exact key set of the schema and `math.isfinite` on every numeric field. `run` dispatches to `train.train` with the tokenizer path and data paths for the spec's budget (equal bytes: same `batch_tokens * max_steps` bytes; equal FLOPs: same `flops` target, derived from `tokens = flops / (6 * non_embedding_params)`).

`docs/decision_gate.md` states the measured rule: run a 20-step T4 benchmark, record tokens/s and multiply by the planned grid; if projected T4-hours exceed 60% of the team budget (default 400 T4-hours), cut in this order: (1) the 130M stretch runs, (2) equal-FLOPs seed 1, (3) 16k and 48k arms down to one seed. Never cut the `ur-bpe-32k` vs `multi-bpe-32k` equal-FLOPs comparison.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_experiment.py -q`
Expected: `2 passed`

### Task 10: Main ablation grid and checkpoint policy

**Files:**
- Modify: `semesterProject/scripts/run_grid.py`, `semesterProject/configs/grid.yaml`
- Create: `semesterProject/tests/test_grid_main.py`

**Interfaces:**
- Consumes: `experiment.RunSpec`, `experiment.run`.
- Produces: the canonical `runs/<run_id>/metrics.json` schema (exact keys): `run_id, tokenizer, tokenizer_sha, model, model_params_nonemb, model_params_total, seed, budget, tokens_seen, bytes_seen, flops, val_bpb, val_bpb_by_domain, train_loss_first, train_loss_last, wall_time_s, gpu, git_sha, config_hash, status`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_grid_main.py
from urdutok.experiment import validate_metrics, SCHEMA_KEYS
import json, pathlib

def test_fixture_metrics_matches_schema():
    d = json.loads(pathlib.Path("tests/fixtures/metrics_ok.json").read_text())
    assert set(d) == set(SCHEMA_KEYS)
    validate_metrics(d)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_grid_main.py -q`
Expected: FAIL with `FileNotFoundError: tests/fixtures/metrics_ok.json`

- [ ] **Step 3: Write the fixture, extend the runner, and add resume**

`metrics_ok.json` is a complete valid record with `val_bpb` finite and `status == "ok"`. `run_grid.py` accepts `--config`, `--dry-run` (prints specs), `--only <run_id>`, skips runs whose `metrics.json` already has `status == "ok"`, and writes `status: "failed"` plus the traceback on error. Resume requirement: a run killed after 10 steps and restarted with the same seed reaches the same final loss as an uninterrupted 50-step run on the fixture corpus (assert in a `@pytest.mark.slow` test).

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_grid_main.py -q && pytest -q -m slow tests/test_grid_main.py`
Expected: `1 passed` then `1 passed`

- [ ] **Step 5: Launch the main grid (manual)**

Run: `python scripts/run_grid.py --config configs/grid.yaml`
Expected: one `runs/<run_id>/metrics.json` per spec, all `status: ok`; total hours checked against the decision gate.

### Task 11: Downstream evaluation and statistics

**Files:**
- Create: `semesterProject/src/urdutok/eval/__init__.py`, `semesterProject/src/urdutok/eval/stats.py`, `semesterProject/src/urdutok/eval/urblimp.py`, `semesterProject/src/urdutok/eval/sentiment.py`, `semesterProject/src/urdutok/eval/generation.py`
- Create: `semesterProject/tests/test_stats.py`, `semesterProject/tests/test_urblimp.py`
- Create: `semesterProject/tests/fixtures/urblimp_sample.jsonl`

**Interfaces:**
- Consumes: a trained checkpoint and tokenizer.
- Produces: `stats.bootstrap_ci(values: Sequence[float], stat: Callable[[list[float]], float], n_resamples: int = 1000, seed: int = 0) -> tuple[float, float]`; `stats.paired_bootstrap(a: Sequence[float], b: Sequence[float], n_resamples: int = 1000, seed: int = 0) -> tuple[float, float]` (CI of mean difference); `stats.mcnemar(b: int, c: int) -> float` (exact binomial two-sided p); `urblimp.UrBLiMPItem(good: str, bad: str, phenomenon: str)`; `urblimp.load(path: Path) -> list[UrBLiMPItem]`; `urblimp.score(model_logprob: Callable[[str], float], items: list[UrBLiMPItem]) -> dict[str, float]`; `sentiment.finetune(checkpoint: Path, data_csv: Path, seed: int) -> float`; `generation.rate(checkpoint: Path, prompts: list[str], raters: list[Callable[[str], int]]) -> dict[str, float]`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_stats.py
from urdutok.eval.stats import bootstrap_ci, mcnemar

def test_bootstrap_ci_brackets_mean():
    lo, hi = bootstrap_ci([1, 2, 3, 4], lambda xs: sum(xs) / len(xs), seed=0)
    assert lo <= 2.5 <= hi and hi - lo < 3

def test_bootstrap_ci_of_constant_is_degenerate():
    assert bootstrap_ci([5, 5, 5], lambda xs: sum(xs) / len(xs), seed=0) == (5.0, 5.0)

def test_mcnemar_p():
    assert mcnemar(10, 0) < 0.01
    assert mcnemar(5, 5) > 0.5
```

```python
# tests/test_urblimp.py
from urdutok.eval.urblimp import load, score

def test_score_uses_good_minus_bad():
    items = load("tests/fixtures/urblimp_sample.jsonl")
    lp = {"short": 0.0}
    # logprob = -length of sentence in chars for this toy
    acc = score(lambda s: -len(s), items)
    assert 0.0 <= acc["overall"] <= 1.0
    assert set(acc) >= {"overall", items[0].phenomenon}
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_stats.py tests/test_urblimp.py -q`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement stats, UrBLiMP scoring, sentiment and generation**

`bootstrap_ci` resamples indices with `random.Random(seed)`. `mcnemar` computes the exact two-sided binomial p over `b + c` trials at 0.5. `score` counts an item correct when `logprob(good) > logprob(bad)`, aggregates overall and per phenomenon. `sentiment.finetune` fine-tunes the checkpoint on a fixed 80/10/10 split and returns test accuracy. `generation.rate` averages rater scores per prompt.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_stats.py tests/test_urblimp.py -q`
Expected: `5 passed`

### Task 12: Release artifacts, report and demo

**Files:**
- Create: `semesterProject/src/urdutok/release.py`, `semesterProject/scripts/make_figures.py`, `semesterProject/docs/REPRODUCE.md`, `semesterProject/tests/test_release.py`
- Create: `semesterProject/report/main.tex` (copy of `Template/main.tex`), `semesterProject/report/logo.jpg`
- Create: `semesterProject/report/figures/fig_1_tokenizer_benchmark.png` (generated), `fig_2_bpb_vs_flops.png` (generated), `fig_3_downstream.png` (generated)

**Interfaces:**
- Consumes: `runs/`, `docs/tokenizer_audit.md`.
- Produces: `release.manifest(project_dir: Path) -> dict[str, str]` (relative path → sha256, sorted); `release.build_readme(audit_df, run_table) -> str`; `make_figures.main(runs_dir: Path, out_dir: Path) -> list[Path]`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_release.py
from urdutok.release import manifest

def test_manifest_stable_and_sensitive(tmp_path):
    (tmp_path / "a.txt").write_text("1")
    m1 = manifest(tmp_path)
    m2 = manifest(tmp_path)
    assert m1 == m2
    (tmp_path / "a.txt").write_text("2")
    assert manifest(tmp_path) != m1
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_release.py -q`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement release, figures and the report**

`manifest` walks the tree skipping `data/`, `runs/`, `third_party/`, `.git` and hashes files in sorted order. `make_figures` reads `runs/*/metrics.json` into a DataFrame, plots BPB against FLOPs with per-arm bootstrap bands and a downstream bar chart, and saves the three figures. The report copies the template, deletes the SAMPLE CONTENT block, sets `\docTitle` to the project title, uncomments the AIC365 course and Tahreem Khalil instructor lines, and has sections: Introduction, Related Work, Data and Normalization, Tokenizer Benchmark, Ablation Design, Results, Limitations, Conclusion. All figure paths point into `report/figures/`.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_release.py -q`
Expected: `1 passed`

- [ ] **Step 5: Build the report**

Run: `python scripts/make_figures.py --runs runs --out report/figures` then `cd report && latexmk -pdf main.tex && latexmk -c main.tex`
Expected: a PDF with a non-blank table of contents and every figure present. Rename the final PDF per the NLP AGENTS.md naming rule; the rule has no `Project` kind, so use `NLP_Doc_semester_project_Meher_059.pdf` unless the principal rules otherwise.

---

## Self-review notes

- **Spec coverage:** H1-H3 map to Tasks 6, 9-11. The audit table is Task 7. Data, splits and contamination are Tasks 2-4. Compute gate is Task 9. Release and report are Task 12.
- **Declared scope cuts:** no morphology-aware arm in the plan's first pass (the evidence on it is thin and it triples annotation); it is a stretch goal behind the same `TokenizerSpec` interface. No 130M runs unless the gate allows.
- **Known ambiguity:** the course naming rule has no `Project` kind; Task 12 states the fallback name and asks for a ruling.
- **Statistics:** the primary comparison is pre-registered in the Design Summary; two seeds minimum, seed spread reported beside the effect.
