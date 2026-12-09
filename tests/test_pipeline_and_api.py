import pandas as pd
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

import api_server
import forecast_trend
import load_warehouse


# ---------------------------------------------------------------- fixtures
@pytest.fixture(scope="module")
def client(tmp_path_factory):
    """Build a throwaway warehouse in a temp folder so tests never depend on
    (or modify) the committed zambia_warehouse.duckdb file."""
    db_path = tmp_path_factory.mktemp("warehouse") / "test.duckdb"
    mp = pytest.MonkeyPatch()
    mp.setattr(load_warehouse, "DB_PATH", db_path)
    mp.setattr(forecast_trend, "DB_PATH", db_path)
    mp.setattr(api_server, "DB_PATH", db_path)
    mp.delenv("GEMINI_API_KEY", raising=False)  # tests must never call the network

    load_warehouse.main()
    forecast_trend.main()

    yield TestClient(api_server.app)
    mp.undo()


def make_frame(years, values, code="EG.ELC.HYRO.ZS"):
    n = len(years)
    return pd.DataFrame(
        {
            "Country Name": ["Zambia"] * n,
            "Country ISO3": ["ZMB"] * n,
            "Year": years,
            "Indicator Name": ["Hydro share"] * n,
            "Indicator Code": [code] * n,
            "Value": values,
        }
    )


# ------------------------------------------------------------- validation
def test_validate_dataframe_accepts_valid_data():
    cleaned = load_warehouse.validate_dataframe(make_frame([2020, 2021], [84.5, 81.2]))
    assert len(cleaned) == 2
    assert cleaned["Year"].dtype.kind in ("i", "u")
    assert cleaned["Value"].dtype.kind == "f"


def test_validate_dataframe_rejects_duplicate_keys():
    with pytest.raises(ValueError, match="duplicate"):
        load_warehouse.validate_dataframe(make_frame([2020, 2020], [84.5, 85.0]))


def test_validate_dataframe_rejects_missing_columns():
    with pytest.raises(ValueError, match="Missing required columns"):
        load_warehouse.validate_dataframe(pd.DataFrame({"Year": [2020]}))


def test_classify_indicator_domains():
    assert load_warehouse.classify_indicator("EG.ELC.ACCS.ZS", "Access to electricity (% of population)") == (
        "grid_access",
        "percentage",
    )


# --------------------------------------------------------------- forecasts
def test_fit_and_project_generates_scenarios():
    hist = pd.DataFrame(
        {
            "year": list(range(2015, 2025)),
            "value": [90.0, 89.0, 88.5, 87.0, 86.0, 85.5, 84.0, 82.0, 80.0, 78.5],
        }
    )
    out = forecast_trend.fit_and_project(hist, "EG.ELC.HYRO.ZS")
    assert set(out["scenario"]) == {"baseline", "drought_stress"}
    assert out["predicted_value"].between(0, 100).all()


def test_drought_stress_is_below_baseline_for_hydro():
    hist = pd.DataFrame({"year": list(range(2000, 2025)), "value": [80.0] * 25})
    out = forecast_trend.fit_and_project(hist, "EG.ELC.HYRO.ZS")
    pivot = out.pivot(index="forecast_year", columns="scenario", values="predicted_value")
    assert (pivot["drought_stress"] < pivot["baseline"]).all()


# --------------------------------------------------------------------- API
def test_health_endpoint(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["historical_rows"] > 0
    assert body["forecast_rows"] == 36


def test_forecasts_filter_and_validation(client):
    res = client.get("/forecasts", params={"scenario": "baseline"})
    assert res.status_code == 200
    assert {r["scenario"] for r in res.json()["data"]} == {"baseline"}
    assert client.get("/forecasts", params={"scenario": "nonsense"}).status_code == 422


def test_ask_hydro_and_mining_returns_both_series(client):
    res = client.post("/ask", json={"question": "How did mineral exports and hydro share look?"})
    assert res.status_code == 200
    body = res.json()
    assert body["engine"] == "rule_based_hydro_and_mining"
    assert {"hydro_share_pct", "ores_metals_exports_pct"} <= set(body["rows"][0])


def test_ask_rejects_empty_question(client):
    assert client.post("/ask", json={"question": "   "}).status_code == 400


# ---------------------------------------------------------- SQL guardrails
@pytest.mark.parametrize(
    "sql",
    [
        "DROP TABLE fact_sector_metrics",
        "SELECT 1; DROP TABLE fact_sector_metrics",
        "DELETE FROM fact_sector_metrics",
        "COPY fact_sector_metrics TO 'x.csv'",
    ],
)
def test_run_safe_select_blocks_write_sql(client, sql):
    with pytest.raises(HTTPException) as exc:
        api_server.run_safe_select(sql)
    assert exc.value.status_code == 400


def test_run_safe_select_blocks_local_file_reads(client):
    """SELECT-only queries could still read files via read_csv/read_text."""
    with pytest.raises(HTTPException) as exc:
        api_server.run_safe_select("SELECT * FROM read_text('/etc/hostname')")
    assert exc.value.status_code == 400


def test_keywords_inside_string_literals_are_allowed(client):
    rows = api_server.run_safe_select(
        "SELECT indicator_name FROM dim_indicators WHERE indicator_name LIKE '%create%' LIMIT 1"
    )
    assert isinstance(rows, list)


def test_invalid_sql_returns_400_not_500(client):
    with pytest.raises(HTTPException) as exc:
        api_server.run_safe_select("SELECT * FROM table_that_does_not_exist")
    assert exc.value.status_code == 400
