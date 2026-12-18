import math
from collections.abc import Callable, Iterable


def bits_per_byte(mean_loss_nats: float, tokens: int, n_bytes: int) -> float:
    return mean_loss_nats * tokens / math.log(2) / n_bytes


def bpb_by_source(
    docs: Iterable[tuple[str, str]],
    tokenize: Callable[[str], list[int]],
    evaluate: Callable[[list[int]], tuple[float, int]],
) -> dict[str, float]:
    grouped: dict[str, list[str]] = {}
    for source, text in docs:
        grouped.setdefault(source, []).append(text)
    scores: dict[str, float] = {}
    for source in sorted(grouped):
        text = "\n".join(grouped[source])
        ids = tokenize(text)
        n_bytes = len(text.encode("utf-8"))
        if not ids or n_bytes == 0:
            continue
        mean_loss, n_tokens = evaluate(ids)
        if n_tokens == 0:
            continue
        scores[source] = bits_per_byte(mean_loss, n_tokens, n_bytes)
    return scores
