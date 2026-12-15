"""Simulate an unreliable plant network on top of recorded runs."""

import numpy as np

from .data import Run


def transmit(runs: list[Run], mean_delay: float = 0.0, duplicate: float = 0.0,
             seed: int = 0) -> list[tuple[str, int, list[float]]]:
    """Return messages in arrival order.

    Delays are exponential, so most messages are nearly on time and a few are
    very late. All runs start together, which interleaves the devices.
    """
    rng = np.random.default_rng(seed)
    arrivals = []
    for run in runs:
        start = run.seconds[0]
        for ts, values in zip(run.seconds, run.values, strict=True):
            message = (run.name, int(ts), values.tolist())
            for _ in range(1 + (rng.random() < duplicate)):
                delay = rng.exponential(mean_delay) if mean_delay else 0.0
                arrivals.append((ts - start + delay, len(arrivals), message))
    arrivals.sort(key=lambda a: a[:2])
    return [message for _, _, message in arrivals]
