import pytest

from specrag.latency import format_latency, percentile, spread_out, time_calls


def test_percentile_uses_the_nearest_rank():
    values = [5, 1, 4, 2, 3, 10, 9, 8, 7, 6]
    assert percentile(values, 0.5) == 5
    assert percentile(values, 0.9) == 9
    assert percentile(values, 1) == 10
    assert percentile([7], 0.9) == 7


def test_percentile_rejects_bad_input():
    with pytest.raises(ValueError):
        percentile([], 0.5)
    for q in (0, -0.1, 1.5):
        with pytest.raises(ValueError):
            percentile([1, 2], q)


def test_time_calls_returns_one_duration_per_question_in_order():
    ticks = iter([0.0, 1.5, 10.0, 10.25])  # start/stop of the first call, then of the second
    seen = []
    seconds = time_calls(seen.append, ["a", "b"], clock=lambda: next(ticks))
    assert seen == ["a", "b"]
    assert seconds == [1.5, 0.25]


def test_spread_out_takes_items_from_the_whole_list():
    items = list(range(100))
    assert spread_out(items, 4) == [0, 25, 50, 75]
    assert spread_out(items, 1) == [0]
    assert spread_out(items, 100) == items
    assert spread_out(items, 500) == items  # asking for more than exist gives them all


def test_spread_out_needs_at_least_one():
    with pytest.raises(ValueError):
        spread_out([1, 2, 3], 0)


def test_format_latency_reports_the_median_not_the_mean():
    text = format_latency({"search": [0.1, 0.1, 0.1, 1.0]})  # mean 0.325, median 0.1
    assert text.splitlines()[1].split() == ["search", "4", "0.100", "1.000", "1.000"]


def test_format_latency_shows_median_p90_and_slowest():
    text = format_latency({"search (hybrid)": [0.1, 0.2, 0.3, 0.4], "answer": [2.0, 4.0]})
    lines = text.splitlines()
    assert lines[0].startswith("what") and "median" in lines[0] and "p90" in lines[0]
    assert lines[1].split() == ["search", "(hybrid)", "4", "0.250", "0.400", "0.400"]
    assert lines[2].split() == ["answer", "2", "3.000", "4.000", "4.000"]
