import io
import json
from urllib.parse import parse_qs, urlparse
from urllib.error import HTTPError, URLError

import pandas as pd
import pytest

import forecast_trend
import update_data as ud

CODE_A = "EG.ELC.HYRO.ZS"
CODE_B = "TX.VAL.MMTL.ZS.UN"


# ------------------------------------------------------------ fake API helpers
def entry(code, year, value, iso="ZMB"):
    return {
        "indicator": {"id": code, "value": f"Name of {code}"},
        "country": {"id": "ZM", "value": "Zambia"},
        "countryiso3code": iso,
        "date": str(year),
        "value": value,
    }


def payload(code, points, page=1, pages=1):
    meta = {"page": page, "pages": pages, "per_page": "1000", "total": len(points)}  # per_page as str, like the real API
    return [meta, [entry(code, y, v) for y, v in points]]


def make_csv(path, rows):
    df = pd.DataFrame(rows, columns=["Indicator Code", "Year", "Value"])
    df.insert(0, "Country Name", "Zambia")
    df.insert(1, "Country ISO3", "ZMB")
    df.insert(3, "Indicator Name", "Old name for " + df["Indicator Code"])
    ud.write_csv_atomic(df[ud.COLUMNS], path)


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    monkeypatch.setattr(ud, "PAUSE_SECONDS", 0)
    monkeypatch.setattr(ud.time, "sleep", lambda s: None)


# --------------------------------------------------------------------- parsing
def test_build_url_has_country_indicator_and_date_range():
    url = ud.build_url("EG.ELC.HYRO.ZS", 2026, page=2)
    assert "/country/ZMB/indicator/EG.ELC.HYRO.ZS?" in url
    assert "format=json" in url and "date=1960%3A2026" in url and "page=2" in url


def test_parse_page_skips_null_values_and_other_countries():
    data = [{"page": 1, "pages": 1}, [entry(CODE_A, 2023, 80.0), entry(CODE_A, 2024, None), entry(CODE_A, 2022, 5.0, iso="ZWE")]]
    rows, pages = ud.parse_page(data, CODE_A)
    assert [r["Year"] for r in rows] == [2023]
    assert pages == 1


def test_parse_page_accepts_pages_given_as_text():
    _, pages = ud.parse_page([{"pages": "3"}, []], CODE_A)
    assert pages == 3


def test_parse_page_raises_on_api_error_message():
    error = [{"message": [{"id": "120", "key": "Invalid value", "value": "The provided parameter value is not valid"}]}]
    with pytest.raises(ud.DataUpdateError, match="API error"):
        ud.parse_page(error, "BAD.CODE")


def test_parse_page_raises_on_unexpected_shape():
    with pytest.raises(ud.DataUpdateError):
        ud.parse_page({"oops": 1}, CODE_A)


def test_fetch_indicator_follows_pagination(monkeypatch):
    pages = {
        1: payload(CODE_A, [(2024, 1.0)], page=1, pages=2),
        2: payload(CODE_A, [(2023, 2.0)], page=2, pages=2),
    }
    monkeypatch.setattr(ud, "fetch_json", lambda url: pages[int(parse_qs(urlparse(url).query)["page"][0])])
    df = ud.fetch_indicator(CODE_A, 2026)
    assert sorted(df["Year"]) == [2023, 2024]


def test_fetch_indicator_refuses_endless_paging(monkeypatch):
    monkeypatch.setattr(ud, "fetch_json", lambda url: payload(CODE_A, [(2024, 1.0)], pages=999))
    with pytest.raises(ud.DataUpdateError, match="pages"):
        ud.fetch_indicator(CODE_A, 2026)


# --------------------------------------------------------------- fetch_json
class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def test_fetch_json_retries_temporary_failures(monkeypatch):
    calls = {"n": 0}

    def flaky(request, timeout):
        calls["n"] += 1
        if calls["n"] < 3:
            raise URLError("temporary network problem")
        return FakeResponse(json.dumps([{"ok": True}]).encode())

    monkeypatch.setattr(ud, "urlopen", flaky)
    assert ud.fetch_json("https://example.org") == [{"ok": True}]
    assert calls["n"] == 3


def test_fetch_json_does_not_retry_client_errors(monkeypatch):
    calls = {"n": 0}

    def not_found(request, timeout):
        calls["n"] += 1
        raise HTTPError("https://example.org", 404, "Not Found", {}, None)

    monkeypatch.setattr(ud, "urlopen", not_found)
    with pytest.raises(ud.DataUpdateError, match="404"):
        ud.fetch_json("https://example.org")
    assert calls["n"] == 1


def test_fetch_json_gives_up_after_all_retries(monkeypatch):
    monkeypatch.setattr(ud, "urlopen", lambda request, timeout: (_ for _ in ()).throw(URLError("down")))
    with pytest.raises(ud.DataUpdateError, match="Gave up"):
        ud.fetch_json("https://example.org", retries=2)


# ---------------------------------------------------------------------- merging
def existing_frame():
    rows = [
        [CODE_A, 2024, 78.45], [CODE_A, 2023, 87.8],
        [CODE_B, 2024, 72.9], [CODE_B, 2023, 71.3],
    ]
    df = pd.DataFrame(rows, columns=["Indicator Code", "Year", "Value"])
    df.insert(0, "Country Name", "Zambia")
    df.insert(1, "Country ISO3", "ZMB")
    df.insert(3, "Indicator Name", "Old name for " + df["Indicator Code"])
    return df[ud.COLUMNS]


def test_merge_adds_new_year_revises_old_value_and_keeps_layout_and_names():
    fetched = pd.concat(
        [
            pd.DataFrame(ud.parse_page(payload(CODE_A, [(2025, 70.0), (2024, 78.45), (2023, 86.0)]), CODE_A)[0]),
            pd.DataFrame(ud.parse_page(payload(CODE_B, [(2024, 72.9), (2023, 71.3)]), CODE_B)[0]),
        ]
    )
    merged, report = ud.merge_updates(existing_frame(), fetched)

    assert report.has_changes
    assert report.added[["Indicator Code", "Year"]].values.tolist() == [[CODE_A, 2025]]
    assert report.revised[["Indicator Code", "Year", "Old", "New"]].values.tolist() == [[CODE_A, 2023, 87.8, 86.0]]
    # layout: same indicator order, newest year first
    assert merged["Year"].tolist() == [2025, 2024, 2023, 2024, 2023]
    assert merged["Value"].tolist() == [70.0, 78.45, 86.0, 72.9, 71.3]
    # the API's indicator name must not overwrite the name already in the CSV
    assert set(merged["Indicator Name"]) == {"Old name for " + CODE_A, "Old name for " + CODE_B}


def test_merge_with_identical_data_reports_no_changes():
    existing = existing_frame()
    fetched = existing.copy()
    merged, report = ud.merge_updates(existing, fetched)
    assert not report.has_changes
    assert merged.equals(existing.reset_index(drop=True))


def test_merge_never_deletes_rows_missing_from_the_api():
    fetched = pd.DataFrame(ud.parse_page(payload(CODE_A, [(2024, 78.45)]), CODE_A)[0])
    merged, _ = ud.merge_updates(existing_frame(), fetched)
    assert len(merged) == 4


def test_tiny_float_noise_is_not_treated_as_a_revision():
    assert not ud.values_differ(4.25715558615297, 4.257155586152970001)
    assert ud.values_differ(4.25, 4.26)


def test_format_value_matches_the_original_file_style():
    assert ud.format_value(15.0) == "15"
    assert ud.format_value(7.5) == "7.5"
    assert ud.format_value(3.02306244179918e-05) == "3.02306244179918e-05"


# ------------------------------------------------------------------------- main
def fake_api(monkeypatch, responses):
    """responses: {code: payload or Exception}"""

    def fake(url):
        code = url.split("/indicator/")[1].split("?")[0]
        result = responses[code]
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(ud, "fetch_json", fake)


def test_main_updates_the_csv_and_reports(monkeypatch, tmp_path, capsys):
    csv_path = tmp_path / "data.csv"
    make_csv(csv_path, [[CODE_A, 2024, 78.45], [CODE_B, 2024, 72.9]])
    summary = tmp_path / "summary.md"
    fake_api(monkeypatch, {CODE_A: payload(CODE_A, [(2025, 70.0), (2024, 78.45)]), CODE_B: payload(CODE_B, [(2024, 72.9)])})

    assert ud.main(["--csv", str(csv_path), "--summary-file", str(summary)]) == 0

    result = pd.read_csv(csv_path)
    assert sorted(result[result["Indicator Code"] == CODE_A]["Year"]) == [2024, 2025]
    assert "New observations: 1" in summary.read_text()
    assert "Updated data.csv" in capsys.readouterr().out


def test_main_dry_run_writes_nothing(monkeypatch, tmp_path):
    csv_path = tmp_path / "data.csv"
    make_csv(csv_path, [[CODE_A, 2024, 78.45]])
    before = csv_path.read_bytes()
    fake_api(monkeypatch, {CODE_A: payload(CODE_A, [(2025, 70.0), (2024, 78.45)])})
    assert ud.main(["--csv", str(csv_path), "--dry-run"]) == 0
    assert csv_path.read_bytes() == before


def test_main_does_not_touch_the_file_when_nothing_changed(monkeypatch, tmp_path, capsys):
    csv_path = tmp_path / "data.csv"
    make_csv(csv_path, [[CODE_A, 2024, 78.45]])
    before = csv_path.read_bytes()
    fake_api(monkeypatch, {CODE_A: payload(CODE_A, [(2024, 78.45)])})
    assert ud.main(["--csv", str(csv_path)]) == 0
    assert csv_path.read_bytes() == before
    assert "Already up to date" in capsys.readouterr().out


def test_main_keeps_old_data_for_a_single_failed_indicator(monkeypatch, tmp_path):
    csv_path = tmp_path / "data.csv"
    codes = [f"X.{i}.ZS" for i in range(5)] + [CODE_A]
    make_csv(csv_path, [[c, 2024, 10.0 + i] for i, c in enumerate(codes)])
    responses = {c: payload(c, [(2025, 11.0), (2024, 10.0 + i)]) for i, c in enumerate(codes)}
    responses[CODE_A] = ud.DataUpdateError("retired indicator")
    fake_api(monkeypatch, responses)

    assert ud.main(["--csv", str(csv_path)]) == 0  # 1 of 6 failing is under the 25% limit
    result = pd.read_csv(csv_path)
    assert len(result[result["Indicator Code"] == CODE_A]) == 1  # old row kept
    assert 2025 in set(result[result["Indicator Code"] == "X.0.ZS"]["Year"])  # others updated


def test_main_aborts_without_writing_when_too_many_indicators_fail(monkeypatch, tmp_path, capsys):
    csv_path = tmp_path / "data.csv"
    make_csv(csv_path, [[CODE_A, 2024, 78.45], [CODE_B, 2024, 72.9]])
    before = csv_path.read_bytes()
    fake_api(monkeypatch, {CODE_A: ud.DataUpdateError("down"), CODE_B: ud.DataUpdateError("down")})
    assert ud.main(["--csv", str(csv_path)]) == 1
    assert csv_path.read_bytes() == before
    assert "Too many failures" in capsys.readouterr().out


def test_failed_write_never_leaves_a_broken_csv(tmp_path, monkeypatch):
    csv_path = tmp_path / "data.csv"
    make_csv(csv_path, [[CODE_A, 2024, 78.45]])
    before = csv_path.read_bytes()
    monkeypatch.setattr(ud, "format_value", lambda v: (_ for _ in ()).throw(RuntimeError("disk problem")))
    with pytest.raises(RuntimeError):
        ud.write_csv_atomic(existing_frame(), csv_path)
    assert csv_path.read_bytes() == before
    assert [p.name for p in tmp_path.iterdir()] == ["data.csv"]  # temp file cleaned up


# ----------------------------- why live data needed a forecasting fix (see forecast_trend.py)
def test_forecast_years_follow_the_latest_observed_year():
    """When new data arrives, forecasts must start the year AFTER it, not at a hard-coded year."""
    df = pd.DataFrame({"year": list(range(2000, 2026)), "value": [50.0 + (i % 4) for i in range(26)]})
    out = forecast_trend.fit_and_project(df, "X.ZS")
    assert sorted(out["forecast_year"].unique()) == list(range(2026, 2032))
