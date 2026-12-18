from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class UrBLiMPItem:
    good: str
    bad: str
    phenomenon: str


def load(path: Path) -> list[UrBLiMPItem]:
    items = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        items.append(UrBLiMPItem(good=row["good"], bad=row["bad"], phenomenon=row["phenomenon"]))
    return items


def score(
    model_logprob: Callable[[str], float],
    items: list[UrBLiMPItem],
) -> dict[str, float]:
    hits: dict[str, list[int]] = {}
    for item in items:
        correct = int(model_logprob(item.good) > model_logprob(item.bad))
        hits.setdefault(item.phenomenon, []).append(correct)
    result = {phenomenon: sum(xs) / len(xs) for phenomenon, xs in hits.items()}
    total = [x for xs in hits.values() for x in xs]
    result["overall"] = sum(total) / len(total) if total else 0.0
    return result
