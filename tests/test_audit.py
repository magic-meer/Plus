import pandas as pd
import pytest
from tokenizers import Tokenizer, models

from urdutok.tokenizer.audit import (
    COLUMNS,
    FrontierSpec,
    _flores_files_dir,
    _resolve_samples,
    audit,
    main,
    render_markdown,
)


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


def test_audit_measures_a_loadable_model(tmp_path):
    (tmp_path / "urd_Arab.devtest").write_text("abcd\n", encoding="utf-8")
    (tmp_path / "eng_Latn.devtest").write_text("abcd\n", encoding="utf-8")

    row = audit([FrontierSpec("ok/model", "rev1", "OK")], ["abcd"], tmp_path, loader=fake_loader).iloc[0]
    assert row["status"] == "OK"
    assert row["vocab"] == 4
    assert row["premium"] == 1.0


def test_render_markdown_sorts_premium_ascending_with_skips_last():
    rows = [
        {"name": "high", "vocab": 10, "fertility": 1.0, "bytes_per_token": 2.0, "renyi": 0.5, "premium": 1.9, "status": "OK"},
        {"name": "skip", "vocab": None, "fertility": None, "bytes_per_token": None, "renyi": None, "premium": None, "status": "SKIPPED: OSError"},
        {"name": "low", "vocab": 10, "fertility": 1.0, "bytes_per_token": 2.0, "renyi": 0.5, "premium": 1.2, "status": "OK"},
    ]
    markdown = render_markdown(pd.DataFrame(rows, columns=COLUMNS))
    assert markdown.index("low") < markdown.index("high") < markdown.index("skip")


def test_resolve_samples_flat_layout(tmp_path):
    path = tmp_path / "urd_Arab.devtest"
    path.write_text("abcd\n", encoding="utf-8")
    assert _resolve_samples(tmp_path) == path
    assert _flores_files_dir(tmp_path) == tmp_path


def test_resolve_samples_nested_layout(tmp_path):
    nested = tmp_path / "devtest"
    nested.mkdir()
    path = nested / "urd_Arab.devtest"
    path.write_text("abcd\n", encoding="utf-8")
    assert _resolve_samples(tmp_path) == path
    assert _flores_files_dir(tmp_path) == nested


def test_resolve_samples_error_names_both_paths(tmp_path):
    with pytest.raises(FileNotFoundError) as excinfo:
        _resolve_samples(tmp_path)
    message = str(excinfo.value)
    assert str(tmp_path / "urd_Arab.devtest") in message
    assert str(tmp_path / "devtest" / "urd_Arab.devtest") in message


def test_cli_missing_samples_exits_without_traceback(tmp_path, capsys):
    config = tmp_path / "frontier.yaml"
    config.write_text("models: []\n", encoding="utf-8")
    with pytest.raises(SystemExit) as excinfo:
        main(["--config", str(config), "--flores", str(tmp_path), "--out", str(tmp_path / "out.md")])
    assert excinfo.value.code == 2
    assert "urd_Arab.devtest" in capsys.readouterr().err
