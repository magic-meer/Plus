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


def test_ingest_wikipedia_config_selects_language(tmp_path: Path, monkeypatch):
    seen = []

    def loader(config):
        seen.append(config)
        return [{"id": "1", "text": "text"}]

    monkeypatch.setattr(ingest, "_load_wikipedia", loader)
    ingest.ingest_wikipedia(tmp_path, config="20231101.en")
    assert seen == ["20231101.en"]
    assert (tmp_path / "wikipedia-en.jsonl").exists()


def test_ingest_text_file(tmp_path: Path):
    source = tmp_path / "cc100.txt"
    source.write_text("first line\n\nsecond line\n", encoding="utf-8")
    m = ingest.ingest_text_file("cc100", source, tmp_path / "out")
    docs = [
        json.loads(line)
        for line in (tmp_path / "out" / "cc100.jsonl").read_text().splitlines()
    ]
    assert [doc["text"] for doc in docs] == ["first line", "second line"]
    assert all(doc["source"] == "cc100" for doc in docs)
    assert m.total_bytes > 0
    assert types.Manifest.from_json(m.to_json()) == m
