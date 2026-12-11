"""Forecast each indicator with the model that backtested best, plus an uncertainty band.

Pipeline per indicator:
  1. Backtest every candidate model (see backtest_forecast.py).
  2. Pick the model with the lowest average error (MAE).
  3. Forecast with it.
  4. Turn the model's past errors into a "likely range" around each forecast.
"""
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

import backtest_forecast as bt

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "zambia_warehouse.duckdb"

TARGET_CODES = bt.TARGET_CODES
HORIZON_STEPS = range(1, bt.MAX_HORIZON + 1)  # forecast 1..6 years after the latest observed year

DEFAULT_MODEL = "trend_all_damp0.5"  # used only if a series is too short to backtest
INTERVAL_COVERAGE = 0.8  # the band should contain the truth about 80% of the time

# Only hydro share is physically tied to rainfall, so only it gets a drought shock.
# (Access to electricity measures connections, not supply reliability, so we do not
#  pretend to know how a drought changes it.)
DROUGHT_SENSITIVE_CODES = {"EG.ELC.HYRO.ZS"}
SEVERE_YEARS_TO_AVERAGE = 2  # the shock = average of the N worst one-year drops on record


def choose_model(results: pd.DataFrame) -> str:
    """Name of the model with the lowest mean absolute error in the backtest."""
    mae = results.groupby("model_name")["abs_error"].mean()
    return str(mae.idxmin())


def interval_half_widths(results: pd.DataFrame, model_name: str) -> dict[int, float]:
    """For each horizon, the error size that 80% of past forecasts stayed within."""
    errors = results[results["model_name"] == model_name]
    widths = errors.groupby("horizon")["abs_error"].quantile(INTERVAL_COVERAGE)
    # Uncertainty should never shrink as we look further ahead, so force it to be non-decreasing.
    monotone = np.maximum.accumulate(widths.to_numpy())
    return {int(h): float(w) for h, w in zip(widths.index, monotone)}


def estimate_stress_shock(series_df: pd.DataFrame) -> float:
    """Size of a 'severe year' for this series, measured from its own history.

    Take every year-on-year change since 2000, keep the worst few drops and average them.
    Returns 0.0 if the series never fell (nothing in the data to base a shock on).
    """
    values = series_df[series_df["year"] >= 2000].sort_values("year")["value"]
    changes = values.diff().dropna()
    if changes.empty:
        return 0.0
    worst = changes.nsmallest(SEVERE_YEARS_TO_AVERAGE)
    return float(min(0.0, worst.mean()))


def project(
    series_df: pd.DataFrame,
    code: str,
    model_name: str,
    widths: dict[int, float],
    shock: float = 0.0,
) -> pd.DataFrame:
    """Forecast with one chosen model. Returns baseline + drought_stress rows with bounds."""
    df = series_df.sort_values("year")
    recent = df[df["year"] >= 2000]
    if len(recent) < 5:
        recent = df

    x = recent["year"].to_numpy(dtype=float)
    y = recent["value"].to_numpy(dtype=float)
    last_year = int(x[-1])
    model = bt.MODELS[model_name]
    is_percentage = code.endswith(".ZS") or code.endswith(".ZS.UN")

    def clip(v: float) -> float:
        return float(np.clip(v, 0.0, 100.0)) if is_percentage else v

    rows = []
    for steps in HORIZON_STEPS:
        yr = last_year + steps
        baseline = clip(model(x, y, steps))

        if widths:
            half = widths.get(steps, widths[max(widths)])  # beyond the tested horizons, reuse the widest
            lower, upper = clip(baseline - half), clip(baseline + half)
        else:
            lower = upper = None

        for scenario, delta in (("baseline", 0.0), ("drought_stress", shock)):
            rows.append(
                {
                    "indicator_code": code,
                    "forecast_year": yr,
                    "scenario": scenario,
                    "predicted_value": round(clip(baseline + delta), 2),
                    "lower_bound": None if lower is None else round(clip(lower + delta), 2),
                    "upper_bound": None if upper is None else round(clip(upper + delta), 2),
                    "model_name": model_name,
                }
            )
    return pd.DataFrame(rows)


def fit_and_project(series_df: pd.DataFrame, code: str) -> pd.DataFrame:
    """Backtest, choose the best model, and forecast (convenience wrapper)."""
    shock = estimate_stress_shock(series_df) if code in DROUGHT_SENSITIVE_CODES else 0.0
    results = bt.backtest_series(series_df, code)
    if results.empty:
        return project(series_df, code, DEFAULT_MODEL, {}, shock)
    best = choose_model(results)
    return project(series_df, code, best, interval_half_widths(results, best), shock)


def summarize_backtest(results: pd.DataFrame, code: str, chosen: str) -> pd.DataFrame:
    summary = (
        results.groupby("model_name")["abs_error"]
        .agg(mae="mean", n_predictions="count")
        .reset_index()
    )
    summary["mae"] = summary["mae"].round(3)
    summary.insert(0, "indicator_code", code)
    summary["is_chosen"] = summary["model_name"] == chosen
    return summary


def main() -> None:
    con = duckdb.connect(str(DB_PATH))
    try:
        placeholders = ", ".join(["?"] * len(TARGET_CODES))
        hist_df = con.execute(
            f"""
            SELECT indicator_code, year, value
            FROM fact_sector_metrics
            WHERE indicator_code IN ({placeholders})
            ORDER BY indicator_code, year;
            """,
            TARGET_CODES,
        ).df()

        all_forecasts, all_summaries, assumptions = [], [], []
        for code in TARGET_CODES:
            sub = hist_df[hist_df["indicator_code"] == code]
            if sub.empty:
                continue
            shock = estimate_stress_shock(sub) if code in DROUGHT_SENSITIVE_CODES else 0.0
            assumptions.append(
                {
                    "indicator_code": code,
                    "scenario": "drought_stress",
                    "shock_points": round(shock, 2),
                    "method": (
                        f"mean of the {SEVERE_YEARS_TO_AVERAGE} worst one-year changes since 2000"
                        if code in DROUGHT_SENSITIVE_CODES
                        else "no shock applied (indicator not physically tied to rainfall)"
                    ),
                }
            )
            results = bt.backtest_series(sub, code)
            if results.empty:
                all_forecasts.append(project(sub, code, DEFAULT_MODEL, {}, shock))
                continue
            best = choose_model(results)
            all_forecasts.append(project(sub, code, best, interval_half_widths(results, best), shock))
            all_summaries.append(summarize_backtest(results, code, best))

        forecast_df = pd.concat(all_forecasts, ignore_index=True)
        summary_df = pd.concat(all_summaries, ignore_index=True)

        con.execute("BEGIN TRANSACTION;")
        con.execute("""
            CREATE OR REPLACE TABLE fact_forecasts (
                indicator_code VARCHAR NOT NULL,
                forecast_year INTEGER NOT NULL,
                scenario VARCHAR NOT NULL,
                predicted_value DOUBLE NOT NULL,
                lower_bound DOUBLE,
                upper_bound DOUBLE,
                model_name VARCHAR NOT NULL,
                PRIMARY KEY (indicator_code, forecast_year, scenario)
            );
        """)
        con.execute("""
            CREATE OR REPLACE TABLE fact_model_backtest (
                indicator_code VARCHAR NOT NULL,
                model_name VARCHAR NOT NULL,
                mae DOUBLE NOT NULL,
                n_predictions INTEGER NOT NULL,
                is_chosen BOOLEAN NOT NULL,
                PRIMARY KEY (indicator_code, model_name)
            );
        """)
        con.execute("""
            CREATE OR REPLACE TABLE fact_scenario_assumptions (
                indicator_code VARCHAR NOT NULL,
                scenario VARCHAR NOT NULL,
                shock_points DOUBLE NOT NULL,
                method VARCHAR NOT NULL,
                PRIMARY KEY (indicator_code, scenario)
            );
        """)
        con.register("staging_assumptions", pd.DataFrame(assumptions))
        con.execute("INSERT INTO fact_scenario_assumptions SELECT * FROM staging_assumptions;")
        con.register("staging_forecasts", forecast_df)
        con.register("staging_backtest", summary_df)
        con.execute("""
            INSERT INTO fact_forecasts
                (indicator_code, forecast_year, scenario, predicted_value, lower_bound, upper_bound, model_name)
            SELECT indicator_code, forecast_year, scenario, predicted_value, lower_bound, upper_bound, model_name
            FROM staging_forecasts;
        """)
        con.execute("""
            INSERT INTO fact_model_backtest
            SELECT indicator_code, model_name, mae, n_predictions, is_chosen FROM staging_backtest;
        """)
        con.execute("COMMIT;")

        print("Chosen model per indicator (lowest backtest error):\n")
        print(
            summary_df[summary_df["is_chosen"]][["indicator_code", "model_name", "mae"]].to_string(index=False)
        )
        print("\nDrought-stress assumptions (measured from the data):\n")
        print(pd.DataFrame(assumptions)[["indicator_code", "shock_points", "method"]].to_string(index=False))
        print("\nBaseline forecasts with 80% likely range:\n")
        preview = con.execute("""
            SELECT f.indicator_code, f.forecast_year, f.predicted_value, f.lower_bound, f.upper_bound
            FROM fact_forecasts f
            WHERE f.scenario = 'baseline'
              AND f.forecast_year IN (
                  SELECT MIN(forecast_year) FROM fact_forecasts
                  UNION SELECT MAX(forecast_year) FROM fact_forecasts
              )
            ORDER BY f.indicator_code, f.forecast_year;
        """).df()
        print(preview.to_string(index=False))

    except Exception:
        try:
            con.execute("ROLLBACK;")
        except duckdb.Error:
            pass  # no open transaction (e.g. the error happened after COMMIT); keep the original error
        raise
    finally:
        con.close()


if __name__ == "__main__":
    main()
