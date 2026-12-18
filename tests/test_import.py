from urdutok import paths


def test_paths_resolve_inside_project():
    assert (paths.ROOT / "pyproject.toml").exists()
    for p in (paths.DATA_DIR, paths.RUNS_DIR, paths.CONFIGS_DIR):
        assert p.is_relative_to(paths.ROOT)
