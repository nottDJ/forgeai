"""Tool registry the factory chooses from.

Each tool declares *when it is needed* and a hard *precondition*. The generator's
LLM proposes tools with a justification quoted from the requirements; the
precondition and the quote check then decide (see generator.select_tools).
"""
from __future__ import annotations

import ast
import csv
import datetime as dt
import json
import operator
import re
import urllib.parse
import urllib.request
from pathlib import Path

from .retrieval import content_terms

REGISTRY = {
    "csv_lookup": {
        "description": "Look up rows in a CSV table from the knowledge folder. Args: {\"query\": str, \"column\": str|null, \"value\": str|null}",
        "needed_when": "users ask for specific records, prices, codes, quantities or attributes stored in a tabular CSV file",
        "precondition": "the document folder contains at least one CSV file",
    },
    "calculator": {
        "description": "Evaluate an arithmetic expression. Args: {\"expression\": str} e.g. \"12 * 45.5 * 0.95\"",
        "needed_when": "answers require arithmetic on numbers from the documents: totals, quantities x prices, discounts, pro-rating, day counts",
        "precondition": "the requirements mention computing, totals, costs, quantities, discounts or other arithmetic",
    },
    "weather": {
        "description": "Current weather and 3-day forecast for a named place via open-meteo (no key). Args: {\"place\": str}",
        "needed_when": "users ask about weather, sea/wind conditions or forecasts for a location",
        "precondition": "the requirements explicitly mention weather, forecasts, wind or sea conditions",
    },
    "current_date": {
        "description": "Return today's date and weekday. Args: {}",
        "needed_when": "answers depend on today's date: deadlines, 'how many days until', delivery dates, expiry",
        "precondition": "the requirements mention dates relative to today, deadlines, delivery dates or expiry",
    },
}

# Deterministic precondition keywords (checked against requirements text, not the LLM's claim)
PRECONDITION_TERMS = {
    "calculator": r"calculat|comput|total|sum|cost|price|quantit|discount|multipl|pro-?rat|how much|how many|amount|budget",
    "weather": r"weather|forecast|wind|sea state|swell|temperature|storm|rain",
    "current_date": r"today|current date|deadline|expir|days until|days left|due date|overdue|this (week|month)",
}


# ----------------------------------------------------------------- tool impls
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow, ast.Mod: operator.mod, ast.USub: operator.neg, ast.UAdd: operator.pos,
        ast.FloorDiv: operator.floordiv}


def calculator(expression: str) -> str:
    expr = str(expression).replace("x", "*").replace("×", "*").replace(",", "").replace("^", "**")
    expr = re.sub(r"[^0-9+\-*/().% ]", "", expr)

    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            if isinstance(n.op, ast.Pow) and abs(ev(n.right)) > 10:
                raise ValueError("exponent too large")
            return _OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.operand))
        raise ValueError("unsupported expression")
    try:
        val = ev(ast.parse(expr, mode="eval"))
        val = round(val, 4)
        return json.dumps({"expression": expr, "result": int(val) if float(val).is_integer() else val})
    except Exception as e:
        return json.dumps({"error": f"could not evaluate '{expression}': {e}"})


def current_date() -> str:
    d = dt.date.today()
    return json.dumps({"today": d.isoformat(), "weekday": d.strftime("%A")})


def weather(place: str) -> str:
    try:
        q = urllib.parse.urlencode({"name": place, "count": 1})
        geo = json.load(urllib.request.urlopen(f"https://geocoding-api.open-meteo.com/v1/search?{q}", timeout=10))
        if not geo.get("results"):
            return json.dumps({"error": f"place '{place}' not found"})
        g = geo["results"][0]
        q = urllib.parse.urlencode({"latitude": g["latitude"], "longitude": g["longitude"],
                                    "current": "temperature_2m,wind_speed_10m,weather_code",
                                    "daily": "temperature_2m_max,temperature_2m_min,wind_speed_10m_max",
                                    "forecast_days": 3, "timezone": "auto"})
        w = json.load(urllib.request.urlopen(f"https://api.open-meteo.com/v1/forecast?{q}", timeout=10))
        return json.dumps({"place": f"{g['name']}, {g.get('country', '')}", "current": w.get("current"),
                           "daily": w.get("daily")})
    except Exception as e:
        return json.dumps({"error": f"weather lookup failed: {e}"})


class CsvTables:
    def __init__(self, doc_folder: str | Path):
        self.tables: dict[str, list[dict]] = {}
        for p in Path(doc_folder).rglob("*.csv"):
            with open(p, newline="", errors="ignore") as f:
                self.tables[p.name] = list(csv.DictReader(f))

    def lookup(self, query: str = "", column: str | None = None, value: str | None = None, limit: int = 5) -> str:
        results = []
        for name, rows in self.tables.items():
            for r in rows:
                if column and value:
                    col = next((c for c in r if c.lower() == str(column).lower()), None)
                    if col and str(value).lower() in str(r[col]).lower():
                        results.append((10.0, name, r))
                    continue
                # Exact id-like token match beats fuzzy overlap
                qt = set(content_terms(query))
                rt = set(content_terms(" ".join(map(str, r.values()))))
                exact = any(str(v).lower() in query.lower() for v in r.values() if len(str(v)) >= 5)
                score = len(qt & rt) / max(1, len(qt)) + (2 if exact else 0)
                if score > 0.3:
                    results.append((score, name, r))
        results.sort(key=lambda x: -x[0])
        if not results:
            return json.dumps({"rows": [], "note": "no matching rows"})
        return json.dumps({"rows": [dict(r, _file=n) for _, n, r in results[:limit]]})


def run_tool(name: str, args: dict, csv_tables: CsvTables | None = None) -> str:
    args = args or {}
    if name == "calculator":
        return calculator(args.get("expression", ""))
    if name == "current_date":
        return current_date()
    if name == "weather":
        return weather(args.get("place", ""))
    if name == "csv_lookup" and csv_tables is not None:
        return csv_tables.lookup(args.get("query", ""), args.get("column"), args.get("value"))
    return json.dumps({"error": f"unknown or unavailable tool {name}"})


# Topics that are answered by a LIVE tool rather than by the documents. The groundability guard
# must not call these "gaps" (the documents were never supposed to contain today's weather).
LIVE_TOPIC_TERMS = {
    "weather": r"weather|forecast|wind|sea state|swell|storm|rain|temperature",
    "current_date": r"today|current date|days until|days left",
}
