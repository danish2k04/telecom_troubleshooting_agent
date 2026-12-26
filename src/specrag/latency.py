"""Latency: how many seconds a search or a full answer takes, measured on real questions."""

import math
import statistics
import time
from collections.abc import Callable, Sequence


def percentile(values: Sequence[float], q: float) -> float:
    """The value below which a share q (0..1) of the values fall: nearest-rank, no averaging."""
    if not values:
        raise ValueError("no values")
    if not 0 < q <= 1:
        raise ValueError(f"q must be in (0, 1], got {q}")
    ordered = sorted(values)
    return ordered[max(math.ceil(q * len(ordered)), 1) - 1]


def time_calls(
    call: Callable[[str], object],
    questions: Sequence[str],
    clock: Callable[[], float] = time.perf_counter,
) -> list[float]:
    """Seconds each call took, one per question, in order."""
    seconds = []
    for question in questions:
        start = clock()
        call(question)
        seconds.append(clock() - start)
    return seconds


def spread_out(items: Sequence, n: int) -> list:
    """n items spread evenly over the list (not just the first n, which may share a topic)."""
    if n < 1:
        raise ValueError(f"n must be at least 1, got {n}")
    if n >= len(items):
        return list(items)
    return [items[i * len(items) // n] for i in range(n)]


def format_latency(rows: dict[str, list[float]]) -> str:
    """A table: one row per thing timed, with the median, the 90th percentile and the slowest."""
    lines = [f"{'what':<22}{'calls':>6}{'median':>10}{'p90':>10}{'slowest':>10}   (seconds)"]
    for name, seconds in rows.items():
        lines.append(
            f"{name:<22}{len(seconds):>6}{statistics.median(seconds):>10.3f}"
            f"{percentile(seconds, 0.9):>10.3f}{max(seconds):>10.3f}"
        )
    return "\n".join(lines)
