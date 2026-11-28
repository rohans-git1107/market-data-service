
import pandas as pd
import pytest

from market_data_service.train import GAP_MS, time_split


def make_df(n_first, n_second, gap_ms):
    """Two stretches of data, 2 seconds apart, separated by a long gap."""
    t1 = [i * 2000 for i in range(n_first)]
    start2 = t1[-1] + gap_ms
    t2 = [start2 + i * 2000 for i in range(n_second)]
    times = t1 + t2
    return pd.DataFrame({"time_ms": times, "label": [i % 2 for i in range(len(times))]})


def test_splits_are_in_time_order_with_gaps_between():
    df = make_df(5000, 5000, gap_ms=2000)
    train, val, test = time_split(df)

    assert train["time_ms"].max() < val["time_ms"].min()
    assert val["time_ms"].max() < test["time_ms"].min()
    assert val["time_ms"].min() - train["time_ms"].max() >= GAP_MS
    assert test["time_ms"].min() - val["time_ms"].max() >= GAP_MS


def test_long_gap_in_logging_does_not_empty_a_split():
    # Regression test: a 5-day gap used to leave the validation set empty.
    five_days_ms = 5 * 24 * 3_600_000
    df = make_df(40_000, 38_000, gap_ms=five_days_ms)
    train, val, test = time_split(df)
    assert len(train) > 0
    assert len(val) > 0
    assert len(test) > 0


def test_too_little_data_raises_a_clear_error():
    df = make_df(5, 5, gap_ms=2000)
    with pytest.raises(ValueError):
        time_split(df)
