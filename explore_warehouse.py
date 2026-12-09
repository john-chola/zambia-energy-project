from pathlib import Path
import duckdb

DB_PATH = Path(__file__).resolve().parent / "zambia_warehouse.duckdb"

query = """
WITH pivoted AS (
    SELECT
        t.decade,
        f.year,
        MAX(CASE WHEN f.indicator_code = 'TX.VAL.MMTL.ZS.UN' THEN f.value END) AS ores_metals_exports_pct,
        MAX(CASE WHEN f.indicator_code = 'NY.GDP.MINR.RT.ZS' THEN f.value END) AS mineral_rents_gdp_pct,
        MAX(CASE WHEN f.indicator_code = 'EG.ELC.HYRO.ZS' THEN f.value END) AS hydro_elec_pct,
        MAX(CASE WHEN f.indicator_code = 'EG.ELC.ACCS.ZS' THEN f.value END) AS elec_access_pct,
        MAX(CASE WHEN f.indicator_code = 'EG.USE.ELEC.KH.PC' THEN f.value END) AS elec_use_kwh_pc
    FROM dim_time t
    LEFT JOIN fact_sector_metrics f
        ON t.year = f.year
    GROUP BY t.decade, f.year
)
SELECT
    decade,
    COUNT(year) AS years_in_decade,
    ROUND(AVG(ores_metals_exports_pct), 2) AS avg_ores_metals_exp_pct,
    ROUND(AVG(mineral_rents_gdp_pct), 2) AS avg_mineral_rents_gdp_pct,
    ROUND(AVG(hydro_elec_pct), 2) AS avg_hydro_elec_pct,
    ROUND(AVG(elec_access_pct), 2) AS avg_elec_access_pct,
    ROUND(AVG(elec_use_kwh_pc), 1) AS avg_elec_kwh_pc
FROM pivoted
WHERE decade >= 1970
GROUP BY decade
ORDER BY decade;
"""

con = duckdb.connect(str(DB_PATH), read_only=True)
try:
    df = con.execute(query).df()
    print(df.to_string(index=False))
finally:
    con.close()