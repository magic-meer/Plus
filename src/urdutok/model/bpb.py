import math


def bits_per_byte(mean_loss_nats: float, tokens: int, n_bytes: int) -> float:
    return mean_loss_nats * tokens / math.log(2) / n_bytes
