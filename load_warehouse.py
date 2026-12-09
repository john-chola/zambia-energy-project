from pathlib import Path
import duckdb
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "energy_mining_zmb.csv"
DB_PATH = BASE_DIR / "zambia_warehouse.duckdb"

REQUIRED_COLUMNS = [
    "Country Name",
    "Country ISO3",
    "Year",
    "Indicator Name",
    "Indicator Code",
    "Value",
]


def classify_indicator(code: str, name: str) -> tuple[str, str]:
    """Map World Bank indicator codes/names to a domain and unit category."""
    name_lower = name.lower()

    # Sector domain
    if code.startswith(("NY.ADJ.DMIN", "NY.GDP.MINR", "TX.VAL.MMTL", "TM.VAL.MMTL")):
        domain = "mining_economy"
    elif code.startswith("EG.ELC.ACCS"):
        domain = "grid_access"
    elif code.startswith(("EG.USE.COMM.GD", "EG.GDP.PUSE", "EG.EGY.PRIM")):
        domain = "energy_efficiency"
    elif code.startswith(("IC.FRM", "IC.ELC")):
        domain = "firm_infrastructure"
    else:
        domain = "energy_supply"

    # Unit category
    if "(kwh)" in name_lower:
        unit = "kwh"
    elif "(days)" in name_lower:
        unit = "days"
    elif "us$" in name_lower:
        unit = "currency_usd"
    elif "per capita" in name_lower:
        unit = "energy_per_capita"
    elif "%" in name_lower:
        unit = "percentage"
    else:
        unit = "intensity_or_ratio"

    return domain, unit


def validate_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    df = df.copy()
    df["Year"] = pd.to_numeric(df["Year"], errors="raise").astype(int)
    df["Value"] = pd.to_numeric(df["Value"], errors="raise").astype(float)

    if df["Value"].isna().any() or df["Year"].isna().any():
        raise ValueError("Found NaN values after numeric coercion.")

    dupes = df.duplicated(subset=["Indicator Code", "Year"]).sum()
    if dupes > 0:
        raise ValueError(f"Found {dupes} duplicate (Indicator Code, Year) rows.")

    return df


def main() -> None:
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"Could not find {CSV_PATH.resolve()}")

    raw_df = pd.read_csv(CSV_PATH)
    df = validate_dataframe(raw_df)

    # 1. Build dim_indicators
    indicators_df = (
        df[["Indicator Code", "Indicator Name"]]
        .drop_duplicates()
        .sort_values("Indicator Code")
        .rename(columns={"Indicator Code": "indicator_code", "Indicator Name": "indicator_name"})
    )
    classifications = indicators_df.apply(
        lambda row: classify_indicator(row["indicator_code"], row["indicator_name"]),
        axis=1,
    )
    indicators_df["sector_domain"] = [c[0] for c in classifications]
    indicators_df["unit_type"] = [c[1] for c in classifications]

    # 2. Build dim_time (full calendar range present in dataset)
    min_year = int(df["Year"].min())
    max_year = int(df["Year"].max())
    years = list(range(min_year, max_year + 1))
    dim_time_df = pd.DataFrame(
        {
            "year": years,
            "decade": [(y // 10) * 10 for y in years],
            "era": [
                "pre_privatization_era" if y < 1997 else "post_liberalization_era"
                for y in years
            ],
        }
    )

    # 3. Build fact_sector_metrics
    fact_df = (
        df[["Indicator Code", "Year", "Value"]]
        .rename(
            columns={
                "Indicator Code": "indicator_code",
                "Year": "year",
                "Value": "value",
            }
        )
        .sort_values(["year", "indicator_code"])
    )

    # 4. Load into DuckDB
    con = duckdb.connect(str(DB_PATH))
    try:
        con.execute("BEGIN TRANSACTION;")

        con.execute("""
            CREATE OR REPLACE TABLE dim_indicators (
                indicator_code VARCHAR PRIMARY KEY,
                indicator_name VARCHAR NOT NULL,
                sector_domain VARCHAR NOT NULL,
                unit_type VARCHAR NOT NULL
            );
        """)

        con.execute("""
            CREATE OR REPLACE TABLE dim_time (
                year INTEGER PRIMARY KEY,
                decade INTEGER NOT NULL,
                era VARCHAR NOT NULL
            );
        """)

        con.execute("""
            CREATE OR REPLACE TABLE fact_sector_metrics (
                indicator_code VARCHAR NOT NULL,
                year INTEGER NOT NULL,
                value DOUBLE NOT NULL,
                PRIMARY KEY (indicator_code, year)
            );
        """)

        con.register("staging_indicators", indicators_df)
        con.register("staging_time", dim_time_df)
        con.register("staging_fact", fact_df)

        con.execute("INSERT INTO dim_indicators SELECT * FROM staging_indicators;")
        con.execute("INSERT INTO dim_time SELECT * FROM staging_time;")
        con.execute("INSERT INTO fact_sector_metrics SELECT * FROM staging_fact;")

        con.execute("COMMIT;")

        print("Successfully loaded zambia_warehouse.duckdb\n")
        print("--- Table Row Counts ---")
        counts = con.execute("""
            SELECT 'dim_indicators' AS table_name, COUNT(*) AS row_count FROM dim_indicators
            UNION ALL
            SELECT 'dim_time', COUNT(*) FROM dim_time
            UNION ALL
            SELECT 'fact_sector_metrics', COUNT(*) FROM fact_sector_metrics;
        """).fetchall()
        for tbl, cnt in counts:
            print(f"  {tbl}: {cnt}")

        print("\n--- Domain Breakdown ---")
        domains = con.execute("""
            SELECT
                d.sector_domain,
                COUNT(DISTINCT d.indicator_code) AS indicators,
                COUNT(f.year) AS fact_rows
            FROM dim_indicators d
            LEFT JOIN fact_sector_metrics f
                ON d.indicator_code = f.indicator_code
            GROUP BY d.sector_domain
            ORDER BY fact_rows DESC;
        """).fetchall()
        for dom, ind_cnt, f_cnt in domains:
            print(f"  {dom}: {ind_cnt} indicators, {f_cnt} rows")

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