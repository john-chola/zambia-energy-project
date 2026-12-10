import numpy as np
import pandas as pd

import backtest_forecast as bt


def linear_series(n=20, start=2000, slope=2.0, base=10.0):
    years = list(range(start, start + n))
    return pd.DataFrame({"year": years, "value": [base + slope * i for i in range(n)]})


def test_naive_uses_only_data_up_to_the_cutoff():
    """No data leakage: the naive prediction must equal the actual value in the cutoff year."""
    df = linear_series()
    res = bt.backtest_series(df, "X.ZS")
    naive = res[res["model_name"] == "naive_last_value"]
    truth = dict(zip(df["year"], df["value"]))
    assert (naive["predicted"] == naive["cutoff_year"].map(truth)).all()


def test_undamped_trend_is_near_perfect_on_a_straight_line():
    res = bt.backtest_series(linear_series(slope=1.0), "X.ZS")
    trend = res[res["model_name"] == "trend_all_undamped"]
    assert trend["abs_error"].max() < 1e-6


def test_predictions_are_clipped_to_percentage_range():
    res = bt.backtest_series(linear_series(slope=5.0, base=50.0), "X.ZS")
    assert res["predicted"].between(0, 100).all()


def test_summary_has_one_row_per_model():
    res = bt.backtest_series(linear_series(), "X.ZS")
    assert set(res["model_name"]) == set(bt.MODELS)
