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


def test_estimate_stress_shock_is_measured_from_history():
    # one 10-point drop and otherwise flat: the two worst changes are -10 and 0 -> mean -5
    values = [80.0] * 10 + [70.0] + [70.0] * 14
    df = pd.DataFrame({"year": list(range(2000, 2025)), "value": values})
    assert forecast_trend.estimate_stress_shock(df) == -5.0


def test_estimate_stress_shock_is_zero_for_a_series_that_never_falls():
    df = pd.DataFrame({"year": list(range(2000, 2025)), "value": [float(i) for i in range(25)]})
    assert forecast_trend.estimate_stress_shock(df) == 0.0


def test_drought_stress_is_below_baseline_for_hydro_only():
    values = [80.0] * 10 + [70.0] + [70.0] * 14
    df = pd.DataFrame({"year": list(range(2000, 2025)), "value": values})
    hydro = forecast_trend.fit_and_project(df, "EG.ELC.HYRO.ZS")
    p = hydro.pivot(index="forecast_year", columns="scenario", values="predicted_value")
    assert (p["drought_stress"] < p["baseline"]).all()

    other = forecast_trend.fit_and_project(df, "EG.ELC.ACCS.ZS")
    q = other.pivot(index="forecast_year", columns="scenario", values="predicted_value")
    assert (q["drought_stress"] == q["baseline"]).all()


def test_assumptions_table_records_the_shock(client):
    rows = api_server.run_safe_select(
        "SELECT indicator_code, shock_points FROM fact_scenario_assumptions ORDER BY indicator_code"
    )
    by_code = {r["indicator_code"]: r["shock_points"] for r in rows}
    assert by_code["EG.ELC.HYRO.ZS"] < 0
    assert by_code["EG.ELC.ACCS.ZS"] == 0 and by_code["TX.VAL.MMTL.ZS.UN"] == 0


def test_choose_model_prefers_trend_on_a_straight_line():
    df = pd.DataFrame({"year": list(range(2000, 2025)), "value": [10.0 + 1.5 * i for i in range(25)]})
    results = forecast_trend.bt.backtest_series(df, "EG.ELC.ACCS.ZS")
    assert forecast_trend.choose_model(results) in ("trend_all_undamped", "trend_last8_undamped")


def test_interval_widths_never_shrink_with_horizon():
    df = pd.DataFrame({"year": list(range(2000, 2025)), "value": [50 + (i % 5) * 3.0 for i in range(25)]})
    results = forecast_trend.bt.backtest_series(df, "X.ZS")
    widths = forecast_trend.interval_half_widths(results, "naive_last_value")
    ordered = [widths[h] for h in sorted(widths)]
    assert ordered == sorted(ordered)


def test_forecast_bounds_surround_the_prediction():
    df = pd.DataFrame({"year": list(range(2000, 2025)), "value": [50 + (i % 5) * 3.0 for i in range(25)]})
    out = forecast_trend.fit_and_project(df, "X.ZS")
    assert (out["lower_bound"] <= out["predicted_value"]).all()
    assert (out["predicted_value"] <= out["upper_bound"]).all()
    assert out["lower_bound"].ge(0).all() and out["upper_bound"].le(100).all()


def test_short_series_still_forecasts_without_bounds():
    df = pd.DataFrame({"year": [2020, 2021, 2022], "value": [50.0, 51.0, 52.0]})
    out = forecast_trend.fit_and_project(df, "X.ZS")
    assert out["lower_bound"].isna().all()
    assert len(out) == 12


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


def test_forecasts_include_uncertainty_bounds(client):
    rows = client.get("/forecasts", params={"scenario": "baseline"}).json()["data"]
    assert all(r["lower_bound"] <= r["predicted_value"] <= r["upper_bound"] for r in rows)


def test_backtest_table_marks_one_chosen_model_per_indicator(client):
    rows = api_server.run_safe_select(
        "SELECT indicator_code, SUM(CASE WHEN is_chosen THEN 1 ELSE 0 END) AS n FROM fact_model_backtest GROUP BY 1"
    )
    assert len(rows) == 3 and all(r["n"] == 1 for r in rows)


def test_chart_data_has_everything_the_dashboard_needs(client):
    body = client.get("/chart-data").json()
    assert len(body["indicators"]) == 3
    for ind in body["indicators"]:
        assert len(ind["history"]) >= 20
        assert len(ind["forecasts"]["baseline"]) == 6
        assert len(ind["forecasts"]["drought_stress"]) == 6
        assert ind["model_name"] and ind["backtest_mae"] > 0
        first = ind["forecasts"]["baseline"][0]
        assert first["lower"] <= first["value"] <= first["upper"]
    hydro = next(i for i in body["indicators"] if i["indicator_code"] == "EG.ELC.HYRO.ZS")
    assert hydro["stress_shock_points"] < 0


def test_chart_data_reports_a_helpful_error_when_forecasts_are_missing(tmp_path, monkeypatch):
    empty_db = tmp_path / "empty.duckdb"
    import duckdb

    duckdb.connect(str(empty_db)).close()
    monkeypatch.setattr(api_server, "DB_PATH", empty_db)
    res = TestClient(api_server.app).get("/chart-data")
    assert res.status_code == 500
    assert "forecast_trend.py" in res.json()["detail"]


def test_chart_script_is_served_as_a_static_file(client):
    res = client.get("/static/charts.js")
    assert res.status_code == 200
    assert "renderChartSvg" in res.text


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
