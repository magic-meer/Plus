import hashlib
import itertools
import json
from collections.abc import Callable, Iterable
from dataclasses import asdict
from pathlib import Path

from urdutok.data.types import Doc, FileEntry, Manifest


def _load_wikipedia(config: str = "20231101.ur") -> Iterable[dict]:
    from datasets import load_dataset

    return load_dataset("wikimedia/wikipedia", config, split="train")


def _write_docs(docs: Iterable[Doc], out_dir: Path, name: str) -> Manifest:
    ordered = sorted(docs, key=lambda doc: doc.id)
    out_dir.mkdir(parents=True, exist_ok=True)
    doc_path = out_dir / name
    doc_path.write_text(
        "".join(json.dumps(asdict(doc), ensure_ascii=False) + "\n" for doc in ordered),
        encoding="utf-8",
    )
    payload = doc_path.read_bytes()
    files = [FileEntry(doc_path.name, hashlib.sha256(payload).hexdigest(), len(payload))]
    manifest = Manifest(files, sum(f.n_bytes for f in files))
    (out_dir / "manifest.json").write_text(manifest.to_json() + "\n", encoding="utf-8")
    return manifest


def _language(config: str) -> str:
    return config.rsplit(".", 1)[-1]


def ingest_wikipedia(
    out_dir: Path,
    loader: Callable[[], Iterable[dict]] | None = None,
    max_articles: int | None = None,
    config: str = "20231101.ur",
) -> Manifest:
    rows = loader() if loader is not None else _load_wikipedia(config)
    if max_articles is not None:
        rows = itertools.islice(rows, max_articles)
    docs = (Doc(str(row["id"]), row["text"], "wikipedia") for row in rows)
    return _write_docs(docs, out_dir, f"wikipedia-{_language(config)}.jsonl")


def ingest_text_file(source: str, path: Path, out_dir: Path) -> Manifest:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    docs = (
        Doc(f"{source}-{index:08d}", line, source)
        for index, line in enumerate(lines)
        if line.strip()
    )
    return _write_docs(docs, out_dir, f"{source}.jsonl")


def check_flores(flores_dir: Path) -> list[str]:
    return sorted(
        path.name.removesuffix(".devtest")
        for path in (flores_dir / "devtest").glob("*.devtest")
    )
