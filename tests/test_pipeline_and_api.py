import importlib
from pathlib import Path
import duckdb
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import load_warehouse
import api_server


def load_forecast_module():
    for module_name in ("forecast_trend", "forecast_trends"):
        try:
            return importlib.import_module(module_name)
        except ModuleNotFoundError:
            continue
    raise ModuleNotFoundError("Could not find forecast_trend.py or forecast_trends.py")


def test_validate_dataframe_accepts_valid_data():
    sample = pd.DataFrame(
        {
            "Country Name": ["Zambia", "Zambia"],
            "Country ISO3": ["ZMB", "ZMB"],
            "Year": [2020, 2021],
            "Indicator Name": [
                "Electricity production from hydroelectric sources (% of total)",
                "Electricity production from hydroelectric sources (% of total)",
            ],
            "Indicator Code": ["EG.ELC.HYRO.ZS", "EG.ELC.HYRO.ZS"],
            "Value": [84.5, 81.2],
        }
    )
    cleaned = load_warehouse.validate_dataframe(sample)
    assert len(cleaned) == 2
    assert cleaned["Year"].dtype.kind in ("i", "u")
    assert cleaned["Value"].dtype.kind == "f"


def test_validate_dataframe_rejects_duplicate_keys():
    dupes = pd.DataFrame(
        {
            "Country Name": ["Zambia", "Zambia"],
            "Country ISO3": ["ZMB", "ZMB"],
            "Year": [2020, 2020],
            "Indicator Name": ["Hydro share", "Hydro share"],
            "Indicator Code": ["EG.ELC.HYRO.ZS", "EG.ELC.HYRO.ZS"],
            "Value": [84.5, 85.0],
        }
    )
    with pytest.raises(ValueError, match="duplicate"):
        load_warehouse.validate_dataframe(dupes)


def test_fit_and_project_generates_scenarios():
    forecast_mod = load_forecast_module()
    hist = pd.DataFrame(
        {
            "year": list(range(2015, 2025)),
            "value": [90.0, 89.0, 88.5, 87.0, 86.0, 85.5, 84.0, 82.0, 80.0, 78.5],
        }
    )
    out = forecast_mod.fit_and_project(hist, "EG.ELC.HYRO.ZS")
    assert not out.empty
    assert set(out["scenario"].unique()).issubset({"baseline", "drought_stress"})
    assert (out["predicted_value"] >= 0).all()
    assert (out["predicted_value"] <= 100).all()


def test_warehouse_and_api_endpoints():
    db_path = Path(api_server.DB_PATH)
    if not db_path.exists():
        pytest.skip("zambia_warehouse.duckdb not built yet; run load_warehouse.py first.")

    con = duckdb.connect(str(db_path), read_only=True)
    try:
        tables = {row[0] for row in con.execute("SHOW TABLES").fetchall()}
    finally:
        con.close()

    assert {"dim_indicators", "dim_time", "fact_sector_metrics"}.issubset(tables)

    client = TestClient(api_server.app)

    health_res = client.get("/health")
    assert health_res.status_code == 200
    health_data = health_res.json()
    assert health_data["status"] == "ok"
    assert health_data["historical_rows"] > 0

    ask_res = client.post(
        "/ask",
        json={"question": "Show hydro share in recent years"},
    )
    assert ask_res.status_code == 200
    ask_data = ask_res.json()
    assert "SELECT" in ask_data["sql"].upper()
    assert ask_data["row_count"] >= 0


def test_ask_blocks_write_sql():
    client = TestClient(api_server.app)
    # Force a dangerous SQL string through run_safe_select directly
    with pytest.raises(Exception):
        api_server.run_safe_select("DROP TABLE fact_sector_metrics")