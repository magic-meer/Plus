from __future__ import annotations

import hashlib
import os
from pathlib import Path

import pandas as pd

SKIP_DIRS = frozenset({"data", "runs", "third_party", ".git", ".venv"})


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def manifest(project_dir: Path) -> dict[str, str]:
    project_dir = Path(project_dir)
    entries: dict[str, str] = {}
    for root, dirs, files in os.walk(project_dir):
        at_root = not Path(root).relative_to(project_dir).parts
        dirs[:] = sorted(
            directory
            for directory in dirs
            if not (at_root and directory in SKIP_DIRS)
        )
        for name in sorted(files):
            path = Path(root) / name
            entries[path.relative_to(project_dir).as_posix()] = _sha256(path)
    return dict(sorted(entries.items()))


def _cell(value: object) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _markdown_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "_No rows._"
    columns = list(frame.columns)
    lines = [
        "| " + " | ".join(str(column) for column in columns) + " |",
        "|" + "|".join("---" for _ in columns) + "|",
    ]
    for _, row in frame.iterrows():
        lines.append("| " + " | ".join(_cell(row[column]) for column in columns) + " |")
    return "\n".join(lines)


def _run_summary(run_table: pd.DataFrame) -> str:
    if run_table.empty:
        return "_No runs yet. Run `scripts/run_grid.py`._"
    required = {"tokenizer", "model", "budget", "val_bpb"}
    if not required.issubset(run_table.columns):
        return _markdown_table(run_table)
    rows = []
    for (tokenizer, model, budget), group in run_table.groupby(
        ["tokenizer", "model", "budget"], sort=True
    ):
        values = group["val_bpb"].astype(float)
        spread = values.std(ddof=1) if len(values) > 1 else 0.0
        rows.append(
            {
                "tokenizer": tokenizer,
                "model": model,
                "budget": budget,
                "runs": len(values),
                "mean val_bpb": f"{values.mean():.4f}",
                "seed spread": f"{spread:.4f}",
            }
        )
    return _markdown_table(pd.DataFrame(rows))


def build_readme(audit_df: pd.DataFrame, run_table: pd.DataFrame) -> str:
    audit_section = (
        _markdown_table(audit_df)
        if not audit_df.empty
        else "_No audit rows yet. Run the frontier audit described in `docs/REPRODUCE.md`._"
    )
    return "\n".join(
        [
            "# UrduTok",
            "",
            "Urdu tokenizer benchmark and controlled ablation. Every number here is",
            "generated from `runs/<run_id>/metrics.json` or the tokenizer audit, never",
            "typed by hand.",
            "",
            "## Frontier tokenizer audit",
            "",
            audit_section,
            "",
            "## Experiment runs",
            "",
            _run_summary(run_table),
            "",
            "## Reproduce",
            "",
            "See `docs/REPRODUCE.md`.",
            "",
        ]
    )
