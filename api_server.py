import os
import re
from pathlib import Path
from typing import Literal

import duckdb
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel

from fastapi.responses import FileResponse



BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "zambia_warehouse.duckdb"
TEMPLATE_PATH = BASE_DIR / "templates" / "index.html"

app = FastAPI(
    title="ZamGrid & Mineral Intel API",
    description="Analytical & forecasting API for Zambia energy and mining indicators.",
    version="0.1.0",
)


class QuestionRequest(BaseModel):
    question: str


def get_readonly_connection() -> duckdb.DuckDBPyConnection:
    if not DB_PATH.exists():
        raise HTTPException(status_code=500, detail="Warehouse database not found.")
    return duckdb.connect(str(DB_PATH), read_only=True)


def run_safe_select(sql: str) -> list[dict]:
    """Allow only single read-only SELECT/WITH queries against the warehouse."""
    cleaned = sql.strip().rstrip(";")
    if not re.match(r"^(SELECT|WITH)\b", cleaned, flags=re.IGNORECASE):
        raise HTTPException(status_code=400, detail="Only SELECT or WITH queries are permitted.")
    forbidden = r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|ATTACH|COPY|PRAGMA|TRUNCATE)\b"
    if re.search(forbidden, cleaned, flags=re.IGNORECASE):
        raise HTTPException(status_code=400, detail="Write or administrative SQL is forbidden.")

    con = get_readonly_connection()
    try:
        cur = con.execute(cleaned)
        cols = [desc[0] for desc in cur.description]
        rows = cur.fetchall()
        return [dict(zip(cols, row)) for row in rows]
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
4. fact_forecasts(indicator_code, forecast_year, scenario, predicted_value, model_name)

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

    if "hydro" in q_lower:
        sql = """
            SELECT f.year, f.value AS hydro_share_pct
            FROM fact_sector_metrics f
            WHERE f.indicator_code = 'EG.ELC.HYRO.ZS'
            ORDER BY f.year DESC
            LIMIT 10;
        """
        return sql, "rule_based_hydro"

    if "mineral" in q_lower or "metal" in q_lower or "export" in q_lower or "mining" in q_lower:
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
        "endpoints": ["/health", "/forecasts", "/ask"],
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