import os
import re
from pathlib import Path
from typing import Literal

import duckdb
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel

from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "zambia_warehouse.duckdb"
TEMPLATE_PATH = BASE_DIR / "templates" / "index.html"
STATIC_DIR = BASE_DIR / "static"

MAX_ROWS = 1000

# Defence in depth: this blocklist is only a friendly first filter.
# The real protection is the read-only connection with external access disabled.
BLOCKED_KEYWORDS = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|ATTACH|DETACH|COPY|EXPORT|IMPORT"
    r"|INSTALL|LOAD|PRAGMA|SET|CALL|TRUNCATE)\b",
    flags=re.IGNORECASE,
)

app = FastAPI(
    title="ZamGrid & Mineral Intel API",
    description="Analytical & forecasting API for Zambia energy and mining indicators.",
    version="0.1.0",
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class QuestionRequest(BaseModel):
    question: str


def get_readonly_connection() -> duckdb.DuckDBPyConnection:
    if not DB_PATH.exists():
        raise HTTPException(status_code=500, detail="Warehouse database not found.")
    # read_only: nothing can be written.
    # enable_external_access=False: SQL cannot read local files (read_csv, read_text, glob...)
    # or reach the network, even through a plain SELECT.
    return duckdb.connect(
        str(DB_PATH),
        read_only=True,
        config={"enable_external_access": False},
    )


def strip_literals_and_comments(sql: str) -> str:
    """Remove string literals and comments so keyword checks only see real SQL."""
    no_strings = re.sub(r"'(?:[^']|'')*'", "''", sql)
    no_block = re.sub(r"/\*.*?\*/", " ", no_strings, flags=re.DOTALL)
    return re.sub(r"--[^\n]*", " ", no_block)


def run_safe_select(sql: str) -> list[dict]:
    """Allow only a single read-only SELECT/WITH query against the warehouse."""
    cleaned = sql.strip().rstrip(";").strip()
    checkable = strip_literals_and_comments(cleaned)

    if not re.match(r"^\s*(SELECT|WITH)\b", checkable, flags=re.IGNORECASE):
        raise HTTPException(status_code=400, detail="Only SELECT or WITH queries are permitted.")
    if ";" in checkable:
        raise HTTPException(status_code=400, detail="Only a single statement is permitted.")
    if BLOCKED_KEYWORDS.search(checkable):
        raise HTTPException(status_code=400, detail="Write or administrative SQL is forbidden.")

    con = get_readonly_connection()
    try:
        cur = con.execute(cleaned)
        cols = [desc[0] for desc in cur.description]
        rows = cur.fetchmany(MAX_ROWS)
        return [dict(zip(cols, row)) for row in rows]
    except duckdb.Error as exc:
        # Bad SQL (e.g. written by the LLM) is a client-side problem, not a server crash.
        raise HTTPException(status_code=400, detail=f"Query could not be executed: {exc}")
    finally:
        con.close()


def build_sql_from_question(question: str) -> tuple[str, str]:
    """Generate a read-only SQL query using Gemini if GEMINI_API_KEY is set, else rule-based SQL."""
    q_lower = question.lower()
    api_key = os.getenv("GEMINI_API_KEY")

    if api_key:
        try:
            from google import genai

            client = genai.Client(api_key=api_key)
            prompt = f"""
You are a SQL generator for a DuckDB database with these tables:
1. dim_indicators(indicator_code, indicator_name, sector_domain, unit_type)
2. dim_time(year, decade, era)
3. fact_sector_metrics(indicator_code, year, value)
4. fact_forecasts(indicator_code, forecast_year, scenario, predicted_value, lower_bound, upper_bound, model_name)

Return ONLY a single valid DuckDB SELECT query (no markdown fences, no commentary) answering:
"{question}"
"""
            resp = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt,
            )
            candidate_sql = (resp.text or "").strip().strip("`")
            if candidate_sql.lower().startswith("sql"):
                candidate_sql = candidate_sql[3:].strip()
            return candidate_sql, "gemini-2.5-flash"
        except Exception:
            pass

    # Deterministic fallback when running offline or without an API key
    if "forecast" in q_lower or "2026" in q_lower or "2030" in q_lower or "drought" in q_lower:
        sql = """
            SELECT
                f.indicator_code,
                d.indicator_name,
                f.forecast_year,
                f.scenario,
                f.predicted_value
            FROM fact_forecasts f
            JOIN dim_indicators d ON f.indicator_code = d.indicator_code
            ORDER BY f.forecast_year, f.indicator_code, f.scenario;
        """
        return sql, "rule_based_forecasts"

    wants_hydro = "hydro" in q_lower
    wants_mining = any(w in q_lower for w in ("mineral", "metal", "export", "mining"))

    if wants_hydro and wants_mining:
        # Pivot (long -> wide): one row per year, one column per indicator.
        sql = """
            SELECT
                f.year,
                MAX(CASE WHEN f.indicator_code = 'EG.ELC.HYRO.ZS' THEN f.value END) AS hydro_share_pct,
                MAX(CASE WHEN f.indicator_code = 'TX.VAL.MMTL.ZS.UN' THEN f.value END) AS ores_metals_exports_pct
            FROM fact_sector_metrics f
            WHERE f.indicator_code IN ('EG.ELC.HYRO.ZS', 'TX.VAL.MMTL.ZS.UN')
            GROUP BY f.year
            ORDER BY f.year DESC
            LIMIT 10;
        """
        return sql, "rule_based_hydro_and_mining"

    if wants_hydro:
        sql = """
            SELECT f.year, f.value AS hydro_share_pct
            FROM fact_sector_metrics f
            WHERE f.indicator_code = 'EG.ELC.HYRO.ZS'
            ORDER BY f.year DESC
            LIMIT 10;
        """
        return sql, "rule_based_hydro"

    if wants_mining:
        sql = """
            SELECT f.year, f.value AS ores_metals_exports_pct
            FROM fact_sector_metrics f
            WHERE f.indicator_code = 'TX.VAL.MMTL.ZS.UN'
            ORDER BY f.year DESC
            LIMIT 10;
        """
        return sql, "rule_based_mining"

    sql = """
        SELECT
            d.sector_domain,
            COUNT(DISTINCT d.indicator_code) AS indicator_count,
            COUNT(f.year) AS observation_count
        FROM dim_indicators d
        LEFT JOIN fact_sector_metrics f ON d.indicator_code = f.indicator_code
        GROUP BY d.sector_domain
        ORDER BY observation_count DESC;
    """
    return sql, "rule_based_overview"


@app.get("/")
def serve_ui():
    if TEMPLATE_PATH.exists():
        return FileResponse(TEMPLATE_PATH)
    return {
        "service": "ZamGrid & Mineral Intel API",
        "docs_url": "/docs",
        "endpoints": ["/health", "/forecasts", "/chart-data", "/ask"],
    }


@app.get("/health")
def health_check() -> dict:
    con = get_readonly_connection()
    try:
        counts = con.execute("""
            SELECT
                (SELECT COUNT(*) FROM dim_indicators) AS indicators,
                (SELECT COUNT(*) FROM fact_sector_metrics) AS historical_rows,
                (SELECT COUNT(*) FROM fact_forecasts) AS forecast_rows;
        """).fetchone()
        return {
            "status": "ok",
            "database": str(DB_PATH.name),
            "indicators": counts[0],
            "historical_rows": counts[1],
            "forecast_rows": counts[2],
        }
    finally:
        con.close()


@app.get("/forecasts")
def list_forecasts(
    indicator_code: str | None = Query(default=None),
    scenario: Literal["baseline", "drought_stress"] | None = Query(default=None),
) -> dict:
    clauses = []
    params: list[object] = []

    if indicator_code:
        clauses.append("f.indicator_code = ?")
        params.append(indicator_code)
    if scenario:
        clauses.append("f.scenario = ?")
        params.append(scenario)

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    sql = f"""
        SELECT
            f.indicator_code,
            d.indicator_name,
            f.forecast_year,
            f.scenario,
            f.predicted_value,
            f.lower_bound,
            f.upper_bound,
            f.model_name
        FROM fact_forecasts f
        JOIN dim_indicators d ON f.indicator_code = d.indicator_code
        {where_sql}
        ORDER BY f.forecast_year, f.indicator_code, f.scenario;
    """

    con = get_readonly_connection()
    try:
        cur = con.execute(sql, params)
        cols = [desc[0] for desc in cur.description]
        rows = [dict(zip(cols, row)) for row in cur.fetchall()]
        return {"count": len(rows), "data": rows}
    finally:
        con.close()


def _forecast_points(rows: list[tuple]) -> list[dict]:
    """Turn (year, value, lower, upper) tuples into JSON-friendly dictionaries."""
    return [{"year": y, "value": v, "lower": lo, "upper": hi} for (y, v, lo, hi) in rows]


@app.get("/chart-data")
def chart_data() -> dict:
    """Everything the dashboard needs to draw one chart per forecasted indicator."""
    con = get_readonly_connection()
    try:
        indicators = con.execute(
            """
            SELECT DISTINCT d.indicator_code, d.indicator_name, d.unit_type
            FROM fact_forecasts f
            JOIN dim_indicators d ON d.indicator_code = f.indicator_code
            ORDER BY d.indicator_code;
            """
        ).fetchall()

        result = []
        for code, name, unit_type in indicators:
            history = con.execute(
                "SELECT year, value FROM fact_sector_metrics "
                "WHERE indicator_code = ? AND year >= 2000 ORDER BY year;",
                [code],
            ).fetchall()

            forecasts = {}
            for scenario in ("baseline", "drought_stress"):
                rows = con.execute(
                    "SELECT forecast_year, predicted_value, lower_bound, upper_bound "
                    "FROM fact_forecasts WHERE indicator_code = ? AND scenario = ? "
                    "ORDER BY forecast_year;",
                    [code, scenario],
                ).fetchall()
                forecasts[scenario] = _forecast_points(rows)

            chosen = con.execute(
                "SELECT model_name, mae FROM fact_model_backtest "
                "WHERE indicator_code = ? AND is_chosen;",
                [code],
            ).fetchone()
            shock = con.execute(
                "SELECT shock_points, method FROM fact_scenario_assumptions "
                "WHERE indicator_code = ? AND scenario = 'drought_stress';",
                [code],
            ).fetchone()

            result.append(
                {
                    "indicator_code": code,
                    "indicator_name": name,
                    "unit_type": unit_type,
                    "history": [{"year": y, "value": v} for (y, v) in history],
                    "forecasts": forecasts,
                    "model_name": chosen[0] if chosen else None,
                    "backtest_mae": chosen[1] if chosen else None,
                    "stress_shock_points": shock[0] if shock else None,
                    "stress_method": shock[1] if shock else None,
                }
            )
        return {"indicators": result}
    except duckdb.Error as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Chart data unavailable. Run load_warehouse.py and forecast_trend.py first. ({exc})",
        )
    finally:
        con.close()


@app.post("/ask")
def ask_analyst(payload: QuestionRequest) -> dict:
    if not payload.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    sql, engine = build_sql_from_question(payload.question)
    rows = run_safe_select(sql)
    return {
        "question": payload.question,
        "engine": engine,
        "sql": " ".join(sql.split()),
        "row_count": len(rows),
        "rows": rows,
    }