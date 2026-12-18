import hashlib
import itertools
import json
from collections.abc import Callable, Iterable
from dataclasses import asdict
from pathlib import Path

from urdutok.data.types import Doc, FileEntry, Manifest


def _load_wikipedia() -> Iterable[dict]:
    from datasets import load_dataset

    return load_dataset("wikimedia/wikipedia", "20231101.ur", split="train")


def ingest_wikipedia(
    out_dir: Path,
    loader: Callable[[], Iterable[dict]] | None = None,
    max_articles: int | None = None,
) -> Manifest:
    rows = (loader or _load_wikipedia)()
    if max_articles is not None:
        rows = itertools.islice(rows, max_articles)
    docs = sorted(
        (Doc(str(row["id"]), row["text"], "wikipedia") for row in rows),
        key=lambda doc: doc.id,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    doc_path = out_dir / "wikipedia-ur.jsonl"
    doc_path.write_text(
        "".join(json.dumps(asdict(doc), ensure_ascii=False) + "\n" for doc in docs),
        encoding="utf-8",
    )
    payload = doc_path.read_bytes()
    files = [FileEntry(doc_path.name, hashlib.sha256(payload).hexdigest(), len(payload))]
    manifest = Manifest(files, sum(f.n_bytes for f in files))
    (out_dir / "manifest.json").write_text(manifest.to_json() + "\n", encoding="utf-8")
    return manifest


def check_flores(flores_dir: Path) -> list[str]:
    return sorted(
        path.name.removesuffix(".devtest")
        for path in (flores_dir / "devtest").glob("*.devtest")
    )
