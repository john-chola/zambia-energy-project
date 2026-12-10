"""Backtest the forecasting models: how wrong would each have been in the past?

Idea (rolling-origin evaluation): pretend it is the end of year T, fit on data up to T
only, forecast T+1 .. T+h, then compare with what really happened. Repeat for many T.
Fitting only on the past is what keeps the test honest (no "data leakage").
"""
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "zambia_warehouse.duckdb"

TARGET_CODES = ["EG.ELC.HYRO.ZS", "EG.ELC.ACCS.ZS", "TX.VAL.MMTL.ZS.UN"]
MAX_HORIZON = 6
MIN_TRAIN_POINTS = 8


# ---------------------------------------------------------------- models
# Each model is a function: (years array, values array, steps ahead) -> prediction.
def naive_last_value(x: np.ndarray, y: np.ndarray, steps: int) -> float:
    """Baseline every model must beat: 'tomorrow looks like today'."""
    return float(y[-1])


def make_trend_model(window: int | None, damping: float):
    """Build a trend model. window=None uses all data; damping scales the slope (1 = none)."""

    def model(x: np.ndarray, y: np.ndarray, steps: int) -> float:
        if window is not None and len(x) > window:
            x, y = x[-window:], y[-window:]
        slope, _ = np.polyfit(x, y, deg=1)
        return float(y[-1] + slope * damping * steps)

    return model


def mean_last5(x: np.ndarray, y: np.ndarray, steps: int) -> float:
    """Predict the average of the last 5 values (good for series that bounce around a level)."""
    return float(np.mean(y[-5:]))


MODELS = {
    "naive_last_value": naive_last_value,
    "mean_last5": mean_last5,
    "trend_all_damp0.5": make_trend_model(window=None, damping=0.5),
    "trend_all_undamped": make_trend_model(window=None, damping=1.0),
    "trend_last8_damp0.5": make_trend_model(window=8, damping=0.5),
    "trend_last8_undamped": make_trend_model(window=8, damping=1.0),
}


# -------------------------------------------------------------- backtest
def backtest_series(df: pd.DataFrame, code: str) -> pd.DataFrame:
    """Return one row per (model, cutoff, horizon) with the prediction and the true value."""
    df = df[df["year"] >= 2000].sort_values("year")
    years = df["year"].to_numpy(dtype=float)
    values = df["value"].to_numpy(dtype=float)
    truth = dict(zip(df["year"], df["value"]))

    rows = []
    for end in range(MIN_TRAIN_POINTS, len(years)):  # `end` = number of training points
        x_train, y_train = years[:end], values[:end]
        cutoff = int(x_train[-1])
        for horizon in range(1, MAX_HORIZON + 1):
            target_year = cutoff + horizon
            if target_year not in truth:
                continue
            for name, model in MODELS.items():
                pred = float(np.clip(model(x_train, y_train, horizon), 0, 100))
                rows.append(
                    {
                        "indicator_code": code,
                        "model_name": name,
                        "cutoff_year": cutoff,
                        "horizon": horizon,
                        "predicted": pred,
                        "actual": float(truth[target_year]),
                    }
                )
    if not rows:  # series too short to backtest
        return pd.DataFrame(
            columns=["indicator_code", "model_name", "cutoff_year", "horizon", "predicted", "actual", "abs_error"]
        )
    out = pd.DataFrame(rows)
    out["abs_error"] = (out["predicted"] - out["actual"]).abs()
    return out


def load_history() -> pd.DataFrame:
    con = duckdb.connect(str(DB_PATH), read_only=True)
    try:
        placeholders = ", ".join(["?"] * len(TARGET_CODES))
        return con.execute(
            f"SELECT indicator_code, year, value FROM fact_sector_metrics "
            f"WHERE indicator_code IN ({placeholders}) ORDER BY indicator_code, year",
            TARGET_CODES,
        ).df()
    finally:
        con.close()


def run_backtest() -> pd.DataFrame:
    hist = load_history()
    parts = [backtest_series(hist[hist["indicator_code"] == c], c) for c in TARGET_CODES]
    return pd.concat(parts, ignore_index=True)


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    """Mean absolute error (MAE) per indicator and model, averaged over all horizons."""
    return (
        results.groupby(["indicator_code", "model_name"])["abs_error"]
        .mean()
        .round(2)
        .unstack("model_name")
    )


def main() -> None:
    results = run_backtest()
    pd.set_option("display.width", 200)
    print("Mean absolute error (percentage points) - lower is better\n")
    print(summarize(results).T.to_string())
    print("\nMAE by forecast horizon (years ahead), per model:\n")
    print(results.groupby(["model_name", "horizon"])["abs_error"].mean().round(2).unstack("horizon").to_string())


if __name__ == "__main__":
    main()
