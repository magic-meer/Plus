import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import yaml
from tokenizers import Tokenizer

from urdutok.tokenizer.metrics import (
    bytes_per_token,
    fertility,
    flores_premium,
    renyi_efficiency,
)

COLUMNS = ["name", "vocab", "fertility", "bytes_per_token", "renyi", "premium", "status"]


@dataclass
class FrontierSpec:
    model_id: str
    revision: str
    display_name: str


def load_tokenizer(spec: FrontierSpec) -> Tokenizer:
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(spec.model_id, revision=spec.revision).backend_tokenizer


def _measure(tok: Tokenizer, sample_texts: Sequence[str], flores_dir: Path) -> dict[str, object]:
    return {
        "vocab": tok.get_vocab_size(),
        "fertility": fertility(tok, sample_texts),
        "bytes_per_token": bytes_per_token(tok, sample_texts),
        "renyi": renyi_efficiency(tok, sample_texts),
        "premium": flores_premium(tok, flores_dir),
    }


def audit(
    specs: Sequence[FrontierSpec],
    sample_texts: Sequence[str],
    flores_dir: Path,
    loader: Callable[[FrontierSpec], Tokenizer] | None = None,
) -> pd.DataFrame:
    loader = loader or load_tokenizer
    rows = []
    for spec in specs:
        row: dict[str, object] = dict.fromkeys(COLUMNS)
        row["name"] = spec.display_name
        try:
            row.update(_measure(loader(spec), sample_texts, flores_dir))
            row["status"] = "OK"
        except Exception as exc:  # noqa: BLE001
            row["status"] = f"SKIPPED: {type(exc).__name__}"
        rows.append(row)
    return pd.DataFrame(rows, columns=COLUMNS)


def _cell(value: object) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def render_markdown(df: pd.DataFrame) -> str:
    skipped = df["status"] != "OK"
    measured = df[~skipped].sort_values("premium", na_position="last", kind="stable")
    ordered = pd.concat([measured, df[skipped]])
    lines = [
        "| " + " | ".join(COLUMNS) + " |",
        "|" + "|".join("---" for _ in COLUMNS) + "|",
    ]
    for _, row in ordered.iterrows():
        lines.append("| " + " | ".join(_cell(row[col]) for col in COLUMNS) + " |")
    return "\n".join(lines) + "\n"


def _specs_from_config(path: Path) -> list[FrontierSpec]:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    return [FrontierSpec(**entry) for entry in config["models"]]


def _flores_files_dir(flores_dir: Path) -> Path:
    nested = flores_dir / "devtest"
    return nested if nested.is_dir() else flores_dir


def _resolve_samples(flores_dir: Path, samples: Path | None = None) -> Path:
    if samples is not None:
        if samples.is_file():
            return samples
        raise FileNotFoundError(f"Urdu sample file not found: {samples}")
    candidates = [flores_dir / "urd_Arab.devtest", flores_dir / "devtest" / "urd_Arab.devtest"]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        "Urdu sample file not found; tried " + " and ".join(str(candidate) for candidate in candidates)
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Audit frontier tokenizers on Urdu.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--flores", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--samples", type=Path, default=None)
    args = parser.parse_args(argv)

    try:
        samples_path = _resolve_samples(args.flores, args.samples)
    except FileNotFoundError as exc:
        parser.error(str(exc))
    sample_texts = samples_path.read_text(encoding="utf-8").splitlines()
    df = audit(_specs_from_config(args.config), sample_texts, _flores_files_dir(args.flores))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(render_markdown(df), encoding="utf-8")
    print(render_markdown(df))


if __name__ == "__main__":
    main()
