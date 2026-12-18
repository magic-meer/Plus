import pandas as pd

from urdutok.release import build_readme, manifest


def test_manifest_stable_and_sensitive(tmp_path):
    (tmp_path / "a.txt").write_text("1")
    m1 = manifest(tmp_path)
    m2 = manifest(tmp_path)
    assert m1 == m2
    (tmp_path / "a.txt").write_text("2")
    assert manifest(tmp_path) != m1


def test_manifest_skips_data_runs_third_party_and_git(tmp_path):
    (tmp_path / "keep.txt").write_text("x")
    for name in ("data", "runs", "third_party", ".git", ".venv"):
        skipped = tmp_path / name
        skipped.mkdir()
        (skipped / "secret.bin").write_bytes(b"x")
    assert set(manifest(tmp_path)) == {"keep.txt"}


def test_manifest_skips_only_root_level_directories(tmp_path):
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "raw.bin").write_bytes(b"x")
    nested = tmp_path / "src" / "data"
    nested.mkdir(parents=True)
    (nested / "code.py").write_text("x")
    paths = manifest(tmp_path)
    assert "src/data/code.py" in paths
    assert "data/raw.bin" not in paths


def test_manifest_paths_are_sorted_relative_posix(tmp_path):
    (tmp_path / "b.txt").write_text("b")
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "c.txt").write_text("c")
    paths = list(manifest(tmp_path))
    assert paths == sorted(paths) == ["a/c.txt", "b.txt"]


def _run(run_id, tokenizer, seed, bpb, budget="equal_bytes", model="proxy-30m"):
    return {
        "run_id": run_id,
        "tokenizer": tokenizer,
        "model": model,
        "budget": budget,
        "seed": seed,
        "flops": 1e15,
        "val_bpb": bpb,
        "status": "ok",
    }


def test_build_readme_renders_audit_and_seed_summary():
    audit_df = pd.DataFrame([{"name": "ur-bpe-32k", "premium": 1.05, "status": "OK"}])
    run_table = pd.DataFrame(
        [
            _run("a__s0", "ur-bpe-32k", 0, 1.20),
            _run("a__s1", "ur-bpe-32k", 1, 1.22),
            _run("b__s0", "multi-bpe-32k", 0, 1.30),
        ]
    )
    readme = build_readme(audit_df, run_table)
    assert "| name | premium | status |" in readme
    assert "ur-bpe-32k" in readme
    assert "multi-bpe-32k" in readme
    assert "1.2100" in readme
    assert "| 2 |" in readme
    assert "REPRODUCE.md" in readme


def test_build_readme_handles_missing_inputs():
    readme = build_readme(pd.DataFrame(), pd.DataFrame())
    assert "No audit rows" in readme
    assert "No runs" in readme


def _load_make_figures():
    import importlib.util
    from pathlib import Path

    script = Path(__file__).resolve().parents[1] / "scripts" / "make_figures.py"
    spec = importlib.util.spec_from_file_location("make_figures", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_run(runs_dir, run_id, tokenizer, seed, bpb, flops=1e15, domain_bpb=None):
    import json

    run_dir = runs_dir / run_id
    run_dir.mkdir(parents=True)
    record = {
        "run_id": run_id,
        "tokenizer": tokenizer,
        "model": "proxy-30m",
        "budget": "equal_bytes",
        "seed": seed,
        "flops": flops,
        "val_bpb": bpb,
        "val_bpb_by_domain": domain_bpb if domain_bpb is not None else {"wikipedia": bpb, "flores": bpb + 0.1},
        "status": "ok",
    }
    (run_dir / "metrics.json").write_text(json.dumps(record), encoding="utf-8")


def test_make_figures_empty_runs_writes_labelled_placeholders(tmp_path):
    runs = tmp_path / "runs"
    runs.mkdir()
    paths = _load_make_figures().main(runs, tmp_path / "figures")
    assert [path.name for path in paths] == [
        "fig_1_tokenizer_benchmark.png",
        "fig_2_bpb_vs_flops.png",
        "fig_3_downstream.png",
    ]
    assert all(path.is_file() and path.stat().st_size > 0 for path in paths)


def test_make_figures_fake_runs(tmp_path):
    runs = tmp_path / "runs"
    _write_run(runs, "ur-bpe-32k__proxy__equal_bytes__s0", "ur-bpe-32k", 0, 1.20, flops=1e15)
    _write_run(runs, "ur-bpe-32k__proxy__equal_bytes__s1", "ur-bpe-32k", 1, 1.22, flops=1.1e15)
    _write_run(runs, "multi-bpe-32k__proxy__equal_bytes__s0", "multi-bpe-32k", 0, 1.30, flops=1e15)
    _write_run(runs, "multi-bpe-32k__proxy__equal_bytes__s1", "multi-bpe-32k", 1, 1.34, flops=1.1e15)
    paths = _load_make_figures().main(runs, tmp_path / "figures")
    assert len(paths) == 3
    assert all(path.is_file() and path.stat().st_size > 0 for path in paths)


def test_make_figures_skips_empty_domain_bpb(tmp_path):
    runs = tmp_path / "runs"
    _write_run(runs, "ur-bpe-32k__proxy__equal_bytes__s0", "ur-bpe-32k", 0, 1.20, domain_bpb={})
    paths = _load_make_figures().main(runs, tmp_path / "figures")
    assert paths[2].is_file() and paths[2].stat().st_size > 0
