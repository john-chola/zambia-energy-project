from pathlib import Path

import pandas as pd

CSV_PATH = Path(__file__).resolve().parent / "energy_mining_zmb.csv"

df = pd.read_csv(CSV_PATH)

print("--- First 3 rows ---")
print(df.head(3))

print("\n--- Data types & nulls ---")
print(df.info())

# Check if Year can be converted cleanly to numeric
years_numeric = pd.to_numeric(df["Year"], errors="coerce")
values_numeric = pd.to_numeric(df["Value"], errors="coerce")

print(f"\nNon-numeric Year rows: {years_numeric.isna().sum()}")
print(f"Non-numeric Value rows: {values_numeric.isna().sum()}")

df["Year_num"] = years_numeric
df["Value_num"] = values_numeric

summary = (
    df.dropna(subset=["Year_num"])
    .groupby(["Indicator Code", "Indicator Name"], dropna=False)
    .agg(
        total_rows=("Value", "count"),
        non_null_values=("Value_num", "count"),
        min_year=("Year_num", "min"),
        max_year=("Year_num", "max"),
    )
    .reset_index()
    .sort_values("non_null_values", ascending=False)
)

pd.set_option("display.max_rows", 100)
pd.set_option("display.max_colwidth", 70)
print("\n--- Indicators Summary ---")
print(summary.to_string(index=False))