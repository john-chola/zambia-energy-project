# ZamGrid & Mineral Intel

An end-to-end **Data Engineering** and **Domain-Embedded AI** mini-project exploring Zambia's energy and mining sector dynamics using World Bank / HDX indicators (`1966`–`2025`), a DuckDB star schema, scenario forecasting, and a FastAPI query service with a browser UI.

Built as a practical software engineering and data/AI portfolio project alongside [john-chola.github.io](https://john-chola.github.io).

---

## Domain Context

Zambia's economy combines heavy reliance on ores and metals exports with a power sector historically anchored in hydroelectric generation. This project structures historical sector indicators so engineers, analysts, and students can inspect long-term trends, test `baseline` vs. `drought_stress` projections, and run safe read-only SQL queries against local analytical tables.

---

## Architecture Diagram

```mermaid
flowchart LR
    A["energy_mining_zmb.csv\n(1,452 rows, 41 indicators)"] --> B["load_warehouse.py\n(Validation + Domain Classification)"]
    B --> C[("zambia_warehouse.duckdb\ndim_indicators | dim_time\nfact_sector_metrics")]
    C --> D["forecast_trend.py\n(Baseline & Drought Stress)"]
    D --> E[("fact_forecasts\n(36 scenario rows)")]
    C --> F["api_server.py\n(FastAPI + Read-Only SQL Guardrails)"]
    E --> F
    F --> G["templates/index.html\n(Browser UI at /)"]
    F --> H["/docs & /ask\n(API & NL-to-SQL Endpoint)"]
```

---

## Repository Structure

```text
zambia-energy-project/
├── .github/workflows/ci.yml
├── .gitignore
├── requirements.txt
├── energy_mining_zmb.csv
├── inspect_data.py
├── load_warehouse.py
├── explore_warehouse.py
├── forecast_trend.py
├── api_server.py
├── zambia_warehouse.duckdb
├── templates/
│   └── index.html
└── tests/
    └── test_pipeline_and_api.py
```

---

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Build the Warehouse & Generate Forecasts

```bash
cd zambia-energy-project
python load_warehouse.py
python forecast_trend.py
```

### 3. Start the FastAPI Server & Open the Browser UI

```bash
uvicorn api_server:app --reload
```

Open **`http://127.0.0.1:8000/`** in your browser for the dashboard UI, or **`http://127.0.0.1:8000/docs`** for interactive endpoint testing.

### 4. Run Automated Tests

```bash
python -m pytest -v
```

---

## API Endpoints

* `GET /` — Serves `templates/index.html` (or API metadata if the template file is absent).
* `GET /health` — Confirms DuckDB connectivity and returns indicator, historical row, and forecast row counts.
* `GET /chart-data` — One package per indicator (history, both scenarios with likely ranges, chosen model, backtest error, stress shock) used to draw the dashboard charts.
* `GET /forecasts` — Lists projected rows from `fact_forecasts`, with optional `indicator_code` and `scenario` (`baseline` or `drought_stress`) query filters.
* `POST /ask` — Converts a natural-language question into a validated read-only `SELECT`/`WITH` query (using Gemini when `GEMINI_API_KEY` is configured, with a deterministic rule-based fallback otherwise) and returns matching rows.

---

## Engineering Notes & Lessons Learned

* **Path resolution:** Anchored file paths to `Path(__file__).resolve().parent` so scripts behave consistently regardless of the working directory or VS Code runner.
* **Database initialization:** DuckDB requires a valid database file when connecting—avoiding pre-created empty/non-DuckDB files prevents `_duckdb.IOException` errors.
* **Same-origin browser requests:** Always open the UI via `http://127.0.0.1:8000/` rather than `file://` so relative `fetch()` calls (`/health`, `/forecasts`, `/ask`) resolve against the FastAPI server.
* **Query safety:** `/ask` runs through a read-only DuckDB connection with `enable_external_access=False`, so even a plain `SELECT` cannot read local files (`read_csv`, `read_text`) or the network. The regex guard in `run_safe_select` is only a first filter; the connection settings are the real protection.
* **Tests are self-contained:** the test fixture builds a temporary warehouse, so tests never depend on the committed `.duckdb` file and never call Gemini.

---

## Live data refresh

`update_data.py` downloads the latest figures for every indicator in the CSV from the World Bank Indicators API (no API key needed) and merges them in: new years are added, revised values are updated, nothing is ever deleted.

```bash
python update_data.py --dry-run     # show what would change, write nothing
python update_data.py               # update energy_mining_zmb.csv
python load_warehouse.py && python forecast_trend.py   # rebuild from the new CSV
```

Safety rules: the merged data must pass the same validation as the warehouse loader; the CSV is replaced atomically (a crash cannot leave a half-written file); if too many indicators fail (over 25%) nothing is written; a refresh that finds nothing new leaves the file byte-for-byte identical.

A scheduled GitHub Action (`.github/workflows/data-update.yml`) runs this monthly, rebuilds the warehouse, runs all tests, and opens a **pull request** only if the data changed. The PR body lists new and revised values so a human reviews them before they reach `main`. It needs the repository setting *Settings -> Actions -> General -> "Allow GitHub Actions to create and approve pull requests"* turned on. Forecast years always start the year after each indicator's latest observation, so new data moves the forecasts forward automatically.

## Dashboard charts

`static/charts.js` draws the charts as plain SVG with no external libraries (so it works offline). `renderChartSvg()` is a pure function (data in, SVG text out), which is why it can be unit tested in Node: `node --test tests/charts.test.js`.

## Forecasting method

`backtest_forecast.py` tests several simple models on the past (train up to year T, predict T+1...T+6, compare with reality). `forecast_trend.py` then uses the model with the lowest error for each indicator and builds an 80% likely range from that model's historical errors. The `drought_stress` scenario subtracts a shock measured from the data (average of the two worst one-year falls in hydro share since 2000). Results are stored in `fact_forecasts`, `fact_model_backtest` and `fact_scenario_assumptions`.

## Known Limitations

* Data is annual, national-level World Bank/HDX indicators (several series end in 2021), so this is an exploratory prototype rather than an operational planning tool.
* Likely ranges come from past errors on a short series (about 25 points) and are approximate. The drought-stress shock is measured from the series' own worst one-year drops (hydro share only), not from rainfall or lake-level data, and 2024 is already a drought-hit year in the baseline.
