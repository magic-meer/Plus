from urdutok import paths


def test_paths_resolve_inside_project():
    assert paths.ROOT.name == "semesterProject"
    for p in (paths.DATA_DIR, paths.RUNS_DIR, paths.CONFIGS_DIR):
        assert str(p).startswith(str(paths.ROOT))
