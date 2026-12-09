from pathlib import Path
import duckdb
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "zambia_warehouse.duckdb"

TARGET_CODES = [
    "EG.ELC.HYRO.ZS",      # Hydroelectricity share (% of total)
    "EG.ELC.ACCS.ZS",      # Access to electricity (% of population)
    "TX.VAL.MMTL.ZS.UN",   # Ores and metals exports (% of merchandise exports)
]

HORIZON_YEARS = [2025, 2026, 2027, 2028, 2029, 2030]


def fit_and_project(series_df: pd.DataFrame, code: str) -> pd.DataFrame:
    """Fit a simple trend on recent data (from 2000+) and project baseline + stress scenarios."""
    df = series_df.sort_values("year").copy()
    recent = df[df["year"] >= 2000]
    if len(recent) < 5:
        recent = df

    x = recent["year"].to_numpy(dtype=float)
    y = recent["value"].to_numpy(dtype=float)

    # Fit linear trend with a gentle slope damping so long-run percentages stay realistic
    slope, intercept = np.polyfit(x, y, deg=1)
    damped_slope = slope * 0.5
    last_year = float(x[-1])
    last_val = float(y[-1])

    rows = []
    for yr in HORIZON_YEARS:
        steps = max(0, yr - int(last_year))
        # Anchor smoothly from last observed value
        baseline_val = last_val + damped_slope * steps

        if code.endswith(".ZS") or code.endswith(".ZS.UN"):
            baseline_val = float(np.clip(baseline_val, 0.0, 100.0))

        # Scenario 2: Hydro drought shock (-12 percentage points on hydro share, mild drag on access)
        if code == "EG.ELC.HYRO.ZS":
            shock_val = float(np.clip(baseline_val - 12.0, 0.0, 100.0))
        elif code == "EG.ELC.ACCS.ZS":
            shock_val = float(np.clip(baseline_val - 2.5, 0.0, 100.0))
        else:
            shock_val = baseline_val

        rows.append(
            {
                "indicator_code": code,
                "forecast_year": yr,
                "scenario": "baseline",
                "predicted_value": round(baseline_val, 2),
                "model_name": "damped_linear_trend_v1",
            }
        )
        rows.append(
            {
                "indicator_code": code,
                "forecast_year": yr,
                "scenario": "drought_stress",
                "predicted_value": round(shock_val, 2),
                "model_name": "damped_linear_trend_v1",
            }
        )

    return pd.DataFrame(rows)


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

        all_forecasts = []
        for code in TARGET_CODES:
            sub = hist_df[hist_df["indicator_code"] == code]
            if not sub.empty:
                all_forecasts.append(fit_and_project(sub, code))

        forecast_df = pd.concat(all_forecasts, ignore_index=True)

        con.execute("BEGIN TRANSACTION;")
        con.execute("""
            CREATE OR REPLACE TABLE fact_forecasts (
                indicator_code VARCHAR NOT NULL,
                forecast_year INTEGER NOT NULL,
                scenario VARCHAR NOT NULL,
                predicted_value DOUBLE NOT NULL,
                model_name VARCHAR NOT NULL,
                PRIMARY KEY (indicator_code, forecast_year, scenario)
            );
        """)
        con.register("staging_forecasts", forecast_df)
        con.execute("INSERT INTO fact_forecasts SELECT * FROM staging_forecasts;")
        con.execute("COMMIT;")

        print("Saved projections to fact_forecasts:\n")
        preview = con.execute("""
            SELECT
                f.indicator_code,
                d.indicator_name,
                f.forecast_year,
                f.scenario,
                f.predicted_value
            FROM fact_forecasts f
            JOIN dim_indicators d
                ON f.indicator_code = d.indicator_code
            WHERE f.forecast_year IN (2026, 2030)
            ORDER BY f.indicator_code, f.forecast_year, f.scenario;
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