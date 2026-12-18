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
