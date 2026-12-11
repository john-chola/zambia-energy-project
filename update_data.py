"""Refresh energy_mining_zmb.csv with the latest data from the World Bank Indicators API.

What it does, in order:
  1. Read the current CSV and list the indicator codes it contains.
  2. Download every indicator for Zambia from the API (with retries).
  3. Merge: add new years, update revised values, never delete anything.
  4. Validate the merged table with the same checks the warehouse loader uses.
  5. Write the CSV (only if something changed) and print a report.

Usage:
    python update_data.py --dry-run     # show what would change, write nothing
    python update_data.py               # update energy_mining_zmb.csv

Then rebuild:  python load_warehouse.py && python forecast_trend.py
"""
import argparse
import csv
import json
import math
import os
import sys
import tempfile
import time
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

import pandas as pd

import load_warehouse

BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "energy_mining_zmb.csv"

API_ROOT = "https://api.worldbank.org/v2"
COUNTRY = "ZMB"
START_YEAR = 1960
PER_PAGE = 1000
MAX_PAGES = 20            # safety limit so a bad response can never loop forever
PAUSE_SECONDS = 0.3       # be polite to the API between requests
MAX_FAILURE_RATIO = 0.25  # a few failed indicators are tolerated; many means something is wrong

COLUMNS = ["Country Name", "Country ISO3", "Year", "Indicator Name", "Indicator Code", "Value"]


class DataUpdateError(Exception):
    """Raised when the API returns something we cannot trust or use."""


# ----------------------------------------------------------------- downloading
def build_url(code: str, end_year: int, page: int = 1) -> str:
    query = urlencode(
        {"format": "json", "per_page": PER_PAGE, "date": f"{START_YEAR}:{end_year}", "page": page}
    )
    return f"{API_ROOT}/country/{COUNTRY}/indicator/{quote(code)}?{query}"


def fetch_json(url: str, retries: int = 3, timeout: int = 30):
    """GET a URL and return the parsed JSON, retrying temporary failures with growing waits."""
    request = Request(url, headers={"User-Agent": "zamgrid-updater/1.0", "Accept": "application/json"})
    last_error = None
    for attempt in range(retries):
        try:
            with urlopen(request, timeout=timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            if exc.code < 500 and exc.code != 429:  # our mistake (404, 400...): retrying will not help
                raise DataUpdateError(f"HTTP {exc.code} for {url}") from exc
            last_error = exc
        except (URLError, TimeoutError, json.JSONDecodeError) as exc:
            last_error = exc
        if attempt < retries - 1:
            time.sleep(2 ** attempt)  # wait 1s, then 2s, ...
    raise DataUpdateError(f"Gave up after {retries} attempts: {url} ({last_error})")


def parse_page(payload, code: str) -> tuple[list[dict], int]:
    """Turn one API response into (rows, number_of_pages).

    The API answers [metadata, [entries...]]. Errors come back as [{"message": [...]}].
    Years with no value (null) are skipped, exactly like in the existing CSV.
    """
    if not isinstance(payload, list) or not payload or not isinstance(payload[0], dict):
        raise DataUpdateError(f"{code}: unexpected response shape")
    meta = payload[0]
    if "message" in meta:
        raise DataUpdateError(f"{code}: API error {meta['message']}")

    pages = int(meta.get("pages", 1))  # sometimes numbers arrive as strings
    entries = payload[1] if len(payload) > 1 and payload[1] else []

    rows = []
    for entry in entries:
        value = entry.get("value")
        year_text = str(entry.get("date", ""))
        if value is None or not year_text.isdigit():
            continue
        if entry.get("countryiso3code") != COUNTRY:
            continue
        rows.append(
            {
                "Country Name": entry["country"]["value"],
                "Country ISO3": entry["countryiso3code"],
                "Year": int(year_text),
                "Indicator Name": entry["indicator"]["value"],
                "Indicator Code": code,
                "Value": float(value),
            }
        )
    return rows, pages


def fetch_indicator(code: str, end_year: int) -> pd.DataFrame:
    rows, page, pages = [], 1, 1
    while page <= pages:
        if page > MAX_PAGES:
            raise DataUpdateError(f"{code}: more than {MAX_PAGES} pages, refusing to continue")
        page_rows, pages = parse_page(fetch_json(build_url(code, end_year, page)), code)
        rows.extend(page_rows)
        page += 1
    return pd.DataFrame(rows, columns=COLUMNS)


# --------------------------------------------------------------------- merging
@dataclass
class UpdateReport:
    indicators_checked: int = 0
    failed: dict = field(default_factory=dict)
    added: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=["Indicator Code", "Year", "Value"]))
    revised: pd.DataFrame = field(
        default_factory=lambda: pd.DataFrame(columns=["Indicator Code", "Year", "Old", "New"])
    )

    @property
    def has_changes(self) -> bool:
        return len(self.added) > 0 or len(self.revised) > 0

    def to_markdown(self) -> str:
        lines = [
            "## World Bank data update",
            f"- Indicators checked: {self.indicators_checked}",
            f"- New observations: {len(self.added)}",
            f"- Revised observations: {len(self.revised)}",
            f"- Indicators that failed to download: {len(self.failed)}",
        ]
        if len(self.added):
            newest = self.added.sort_values(["Year", "Indicator Code"], ascending=[False, True]).head(10)
            lines += ["", "**Newest additions:**"]
            lines += [f"- `{r['Indicator Code']}` {int(r['Year'])}: {r['Value']:.4g}" for _, r in newest.iterrows()]
        if len(self.revised):
            rel = (self.revised["New"] - self.revised["Old"]).abs() / self.revised["Old"].abs().clip(lower=1e-12)
            biggest = self.revised.assign(_rel=rel).sort_values("_rel", ascending=False).head(10)
            lines += ["", "**Largest revisions (check these):**"]
            lines += [
                f"- `{r['Indicator Code']}` {int(r['Year'])}: {r['Old']:.4g} -> {r['New']:.4g}"
                for _, r in biggest.iterrows()
            ]
        if self.failed:
            lines += ["", "**Failed (old data kept):**"]
            lines += [f"- `{code}`: {msg}" for code, msg in self.failed.items()]
        return "\n".join(lines)


def values_differ(old: float, new: float) -> bool:
    return not math.isclose(old, new, rel_tol=1e-9, abs_tol=1e-12)


def order_like_original(df: pd.DataFrame, code_order: list[str]) -> pd.DataFrame:
    """Keep the file's existing layout: indicators in their original order, newest year first."""
    rank = {code: i for i, code in enumerate(code_order)}
    ordered = df.assign(_rank=df["Indicator Code"].map(rank), _neg_year=-df["Year"])
    return ordered.sort_values(["_rank", "_neg_year"], kind="stable").drop(columns=["_rank", "_neg_year"])


def merge_updates(existing: pd.DataFrame, fetched: pd.DataFrame) -> tuple[pd.DataFrame, UpdateReport]:
    """Add new observations and update revised ones. Nothing is ever deleted."""
    report = UpdateReport()
    key = ["Indicator Code", "Year"]
    if fetched.empty:
        return existing.copy(), report

    # Keep the names already in the CSV (the API sometimes renames an indicator).
    names = existing.drop_duplicates("Indicator Code").set_index("Indicator Code")["Indicator Name"]
    fetched = fetched.copy()
    fetched["Indicator Name"] = fetched["Indicator Code"].map(names).fillna(fetched["Indicator Name"])

    old_values = existing.set_index(key)["Value"]
    new_values = fetched.set_index(key)["Value"]

    is_new = ~new_values.index.isin(old_values.index)
    report.added = new_values[is_new].reset_index()

    both = new_values[~is_new]
    old_for_both = old_values.loc[both.index]
    changed = [values_differ(o, n) for o, n in zip(old_for_both, both)]
    revised_idx = both.index[changed]
    report.revised = pd.DataFrame(
        {
            "Indicator Code": [i[0] for i in revised_idx],
            "Year": [i[1] for i in revised_idx],
            "Old": old_for_both[changed].to_numpy(),
            "New": both[changed].to_numpy(),
        }
    )

    merged = existing.copy()
    if len(revised_idx):
        updates = new_values.loc[revised_idx]
        lookup = {k: v for k, v in updates.items()}
        merged["Value"] = [
            lookup.get((c, y), v) for c, y, v in zip(merged["Indicator Code"], merged["Year"], merged["Value"])
        ]
    if len(report.added):
        added_rows = fetched.merge(report.added[key], on=key, how="inner")[COLUMNS]
        merged = pd.concat([merged, added_rows], ignore_index=True)

    code_order = list(dict.fromkeys(existing["Indicator Code"])) + sorted(
        set(merged["Indicator Code"]) - set(existing["Indicator Code"])
    )
    return order_like_original(merged, code_order).reset_index(drop=True), report


# ---------------------------------------------------------------------- writing
def format_value(value: float) -> str:
    """Write 15.0 as '15' and everything else with Python's shortest exact form (as the original file does)."""
    if float(value).is_integer() and abs(value) < 1e15:
        return str(int(value))
    return repr(float(value))


def write_csv_atomic(df: pd.DataFrame, path: Path) -> None:
    """Write to a temporary file first, then swap it in, so a crash can never leave a half-written CSV."""
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(COLUMNS)
            for row in df[COLUMNS].itertuples(index=False):
                writer.writerow([*row[:5], format_value(row[5])])
        os.replace(tmp_name, path)
    except BaseException:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)
        raise


def read_csv_exact(path: Path) -> pd.DataFrame:
    """Read the CSV without pandas' fast float parser, which can change the last digit of a value."""
    return pd.read_csv(path, float_precision="round_trip")


# ------------------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Refresh the Zambia CSV from the World Bank API.")
    parser.add_argument("--dry-run", action="store_true", help="show the report but do not write the CSV")
    parser.add_argument("--csv", type=Path, default=CSV_PATH, help="CSV file to update")
    parser.add_argument("--summary-file", type=Path, help="also write the report (Markdown) to this file")
    args = parser.parse_args(argv)

    existing = load_warehouse.validate_dataframe(read_csv_exact(args.csv))
    codes = list(dict.fromkeys(existing["Indicator Code"]))
    end_year = date.today().year

    frames, report_failed = [], {}
    for i, code in enumerate(codes, start=1):
        try:
            frames.append(fetch_indicator(code, end_year))
            print(f"[{i}/{len(codes)}] {code}: ok")
        except DataUpdateError as exc:
            report_failed[code] = str(exc)
            print(f"[{i}/{len(codes)}] {code}: FAILED ({exc})")
        time.sleep(PAUSE_SECONDS)

    if len(report_failed) / len(codes) > MAX_FAILURE_RATIO:
        print(f"\nToo many failures ({len(report_failed)}/{len(codes)}). CSV left unchanged.")
        return 1

    fetched = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=COLUMNS)
    merged, report = merge_updates(existing, fetched)
    report.indicators_checked = len(codes)
    report.failed = report_failed
    load_warehouse.validate_dataframe(merged)  # never write data the warehouse would reject

    text = report.to_markdown()
    print("\n" + text)
    if args.summary_file:
        with open(args.summary_file, "a", encoding="utf-8") as handle:
            handle.write(text + "\n")

    if args.dry_run:
        print("\nDry run: nothing written.")
    elif report.has_changes:
        write_csv_atomic(merged, args.csv)
        print(f"\nUpdated {args.csv.name}. Now run: python load_warehouse.py && python forecast_trend.py")
    else:
        print("\nAlready up to date. Nothing written.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
