import importlib.util
import json
import pathlib

import pytest
import yaml

from urdutok.experiment import SCHEMA_KEYS, validate_metrics

SCRIPT = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "run_grid.py"


def _load_run_grid():
    spec = importlib.util.spec_from_file_location("run_grid", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


run_grid = _load_run_grid()


def test_load_paths_coerces_yaml_values():
    paths = run_grid._load_paths(
        {"paths": {}, "models": {}, "flops_target": "3.0e15", "target_bytes": "50000000"}
    )
    assert isinstance(paths["flops_target"], float)
    assert isinstance(paths["target_bytes"], int)


class _Result:
    final_val_bpb = 1.25


def _write_config(tmp_path: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    (tmp_path / "model.yaml").write_text(yaml.safe_dump({"depth": 2, "width": 32}), encoding="utf-8")
    runs_dir = tmp_path / "runs"
    config = {
        "tokenizers": ["tok-a", "tok-b"],
        "models": {"proxy": str(tmp_path / "model.yaml")},
        "budgets": ["equal_bytes"],
        "seeds": [0],
        "paths": {
            "tokenizers_dir": str(tmp_path / "tokenizers"),
            "train_jsonl": str(tmp_path / "train.jsonl"),
            "valid_jsonl": str(tmp_path / "valid.jsonl"),
            "runs_dir": str(runs_dir),
        },
    }
    path = tmp_path / "grid.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path, runs_dir


def test_fixture_metrics_matches_schema():
    d = json.loads(pathlib.Path("tests/fixtures/metrics_ok.json").read_text())
    assert set(d) == set(SCHEMA_KEYS)
    validate_metrics(d)


def test_metrics_record_is_canonical():
    from types import SimpleNamespace

    from urdutok.experiment import RunSpec, metrics_record

    spec = RunSpec("ur-bpe-32k", "proxy-30m", "equal_flops", 1)
    result = SimpleNamespace(
        tokenizer_sha="ab",
        model_params_nonemb=10,
        model_params_total=20,
        tokens_seen=100,
        bytes_seen=200,
        flops=300.0,
        final_val_bpb=1.5,
        val_bpb_by_domain={"wikipedia": 1.4},
        train_loss_first=9.0,
        train_loss_last=2.0,
        wall_time_s=1.0,
        gpu="cpu",
        git_sha="0" * 40,
        config_hash="cd",
    )
    record = metrics_record(spec, result, target_bytes=1234)
    assert set(record) == set(SCHEMA_KEYS)
    assert record["run_id"] == spec.run_id
    assert record["tokenizer"] == "ur-bpe-32k"
    assert record["model"] == "proxy-30m"
    assert record["seed"] == 1
    assert record["budget"] == "equal_flops"
    assert record["target_bytes"] == 1234
    assert record["val_bpb"] == 1.5
    assert record["status"] == "ok"
    validate_metrics(record)


def test_dry_run_prints_specs(tmp_path, capsys):
    config, _ = _write_config(tmp_path)
    run_grid.main(["--config", str(config), "--dry-run"])
    assert capsys.readouterr().out.split() == [
        "tok-a__proxy__equal_bytes__s0",
        "tok-b__proxy__equal_bytes__s0",
    ]


def test_skips_only_ok_runs(tmp_path, monkeypatch, capsys):
    config, runs_dir = _write_config(tmp_path)
    for run_id, status in [("tok-a__proxy__equal_bytes__s0", "ok"), ("tok-b__proxy__equal_bytes__s0", "running")]:
        path = runs_dir / run_id / "metrics.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({"status": status}), encoding="utf-8")
    calls = []
    monkeypatch.setattr(run_grid, "run", lambda spec, paths: calls.append(spec.run_id) or _Result())
    run_grid.main(["--config", str(config)])
    assert calls == ["tok-b__proxy__equal_bytes__s0"]
    assert "tok-a__proxy__equal_bytes__s0\tskipped" in capsys.readouterr().out


def test_only_filters_specs(tmp_path, monkeypatch):
    config, _ = _write_config(tmp_path)
    calls = []
    monkeypatch.setattr(run_grid, "run", lambda spec, paths: calls.append(spec.run_id) or _Result())
    run_grid.main(["--config", str(config), "--only", "tok-b__proxy__equal_bytes__s0"])
    assert calls == ["tok-b__proxy__equal_bytes__s0"]


def test_failure_writes_failure_record_not_metrics(tmp_path, monkeypatch):
    config, runs_dir = _write_config(tmp_path)

    def boom(spec, paths):
        raise RuntimeError("boom")

    monkeypatch.setattr(run_grid, "run", boom)
    with pytest.raises(SystemExit):
        run_grid.main(["--config", str(config)])
    run_dir = runs_dir / "tok-a__proxy__equal_bytes__s0"
    record = json.loads((run_dir / "failure.json").read_text())
    assert record["status"] == "failed"
    assert "RuntimeError: boom" in record["traceback"]
    assert not (run_dir / "metrics.json").exists()


def test_non_dict_metrics_json_is_not_done(tmp_path, monkeypatch):
    config, runs_dir = _write_config(tmp_path)
    path = runs_dir / "tok-a__proxy__equal_bytes__s0" / "metrics.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(["not", "a", "dict"]), encoding="utf-8")
    calls = []
    monkeypatch.setattr(run_grid, "run", lambda spec, paths: calls.append(spec.run_id) or _Result())
    run_grid.main(["--config", str(config)])
    assert calls == ["tok-a__proxy__equal_bytes__s0", "tok-b__proxy__equal_bytes__s0"]


@pytest.mark.slow
def test_resume_matches_uninterrupted_run(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers

    from urdutok.model import train as train_module

    base = pathlib.Path(__file__).resolve().parent / "fixtures" / "tiny_corpus.txt"
    text = base.read_text(encoding="utf-8")
    reps = max(1, 200_000 // len(text.encode("utf-8")) + 1)
    tok = tmp_path / "tok" / "tokenizer.json"
    tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    trainer = trainers.BpeTrainer(
        vocab_size=256,
        min_frequency=1,
        special_tokens=["[UNK]", "[BOS]", "[EOS]", "[PAD]"],
        show_progress=False,
    )
    tokenizer.train_from_iterator((text * reps).splitlines(), trainer=trainer)
    tok.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(tok))
    corpus = tmp_path / "corpus.jsonl"
    with corpus.open("w", encoding="utf-8") as f:
        for i in range(reps):
            f.write(json.dumps({"id": str(i), "text": text, "source": "fixture"}, ensure_ascii=False) + "\n")

    cfg = train_module.ModelConfig(
        depth=2, width=32, heads=2, kv_heads=1, context=16,
        lr=1e-3, warmup=2, max_steps=50, batch_tokens=32, seed=0, checkpoint_every=10,
    )
    uninterrupted = train_module.train(cfg, tok, corpus, corpus, tmp_path / "uninterrupted")

    real_write = train_module._write_checkpoint

    def kill_after_ten(*args, **kwargs):
        path = real_write(*args, **kwargs)
        if args[4] == 10:
            raise KeyboardInterrupt
        return path

    monkeypatch.setattr(train_module, "_write_checkpoint", kill_after_ten)
    with pytest.raises(KeyboardInterrupt):
        train_module.train(cfg, tok, corpus, corpus, tmp_path / "resumed")
    monkeypatch.setattr(train_module, "_write_checkpoint", real_write)

    checkpoint = torch.load(tmp_path / "resumed" / "ckpt.pt", map_location="cpu", weights_only=True)
    assert checkpoint["stream"]["pos"] == 20
    assert checkpoint["stream"]["order"]

    batches = []
    real_stream = train_module._batch_stream

    def counting_stream(ids, cfg, gen, state=None):
        for batch in real_stream(ids, cfg, gen, state):
            batches.append(1)
            yield batch

    monkeypatch.setattr(train_module, "_batch_stream", counting_stream)
    resumed = train_module.train(cfg, tok, corpus, corpus, tmp_path / "resumed")

    from dataclasses import replace

    with pytest.raises(ValueError, match="config"):
        train_module.train(replace(cfg, lr=cfg.lr * 2), tok, corpus, corpus, tmp_path / "resumed")

    assert len(batches) == 40
    assert resumed.final_val_bpb == pytest.approx(uninterrupted.final_val_bpb, rel=1e-6, abs=1e-9)

