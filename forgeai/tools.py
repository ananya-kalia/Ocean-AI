"""Tool registry. Each tool declares *when it is needed* (signals) and *what it requires*
(preconditions) so the generator's choice can be checked deterministically - an HR agent with a
weather tool is a factory defect."""
from __future__ import annotations

import ast
import datetime as dt
import operator
import re
from dataclasses import dataclass, field
from typing import Any, Callable

import requests

from .docs import Document
from .textutil import content_tokens, normalize


@dataclass
class ToolSpec:
    name: str
    description: str
    args: dict[str, str]
    when_needed: str
    signals: list[str]  # stems/phrases that indicate the need in a brief
    requires_table: bool = False
    fn: Callable[..., Any] | None = field(default=None, repr=False)

    def card(self) -> dict:
        return {"name": self.name, "description": self.description, "args": self.args, "when_needed": self.when_needed}


# ------------------------------------------------------------------------------ calculator
_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
    ast.Pow: operator.pow, ast.Mod: operator.mod, ast.FloorDiv: operator.floordiv, ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}
_FUNCS = {"round": round, "min": min, "max": max, "abs": abs, "sum": lambda *a: sum(a)}


def _eval(node):
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 12:
            raise ValueError("exponent too large")
        return _OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS:
        return _FUNCS[node.func.id](*[_eval(a) for a in node.args])
    raise ValueError(f"unsupported expression element: {ast.dump(node)[:60]}")


def calculator(expression: str) -> dict:
    expr = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", str(expression)).replace("^", "**")
    expr = re.sub(r"(?<=[\d)])\s*[x×]\s*(?=[\d(])", "*", expr)  # "3 x 45" -> "3*45" (but not in "max")
    expr = re.sub(r"[$€£%]", "", expr)
    try:
        val = _eval(ast.parse(expr, mode="eval"))
        if isinstance(val, float):
            val = round(val, 4)
        return {"expression": expression, "result": val}
    except Exception as e:  # noqa: BLE001
        return {"expression": expression, "error": str(e)}


# ------------------------------------------------------------------------------ date
def current_date() -> dict:
    today = dt.date.today()
    return {"date": today.isoformat(), "weekday": today.strftime("%A")}


# ------------------------------------------------------------------------------ weather
def weather(location: str) -> dict:
    """Keyless open-meteo: geocode a place name, then fetch current conditions + 3-day forecast."""
    try:
        g = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search", params={"name": location, "count": 1}, timeout=15
        ).json()
        if not g.get("results"):
            return {"error": f"location not found: {location}"}
        p = g["results"][0]
        w = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": p["latitude"], "longitude": p["longitude"],
                "current": "temperature_2m,wind_speed_10m,precipitation",
                "daily": "temperature_2m_max,temperature_2m_min,wind_speed_10m_max,precipitation_sum",
                "forecast_days": 3, "timezone": "auto",
            },
            timeout=15,
        ).json()
        return {"location": f"{p['name']}, {p.get('country', '')}", "current": w.get("current"), "daily": w.get("daily")}
    except requests.RequestException as e:
        return {"error": f"weather service unavailable: {e}"}


# ------------------------------------------------------------------------------ csv lookup
def make_csv_lookup(tables: list[Document]) -> Callable[..., dict]:
    by_name = {d.doc_id: d for d in tables}

    def csv_lookup(query: str = "", file: str = "", column: str = "", max_rows: int = 8) -> dict:
        """Find rows whose cells match all query terms (any column, or a given column)."""
        targets = [by_name[file]] if file in by_name else list(by_name.values())
        q = normalize(str(query))
        terms = [t for t in re.split(r"\s+", q) if t] if q else []
        exact_ids = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)+", q)  # part-number-like tokens
        results = []
        for d in targets:
            for i, row in enumerate(d.rows):
                cells = {k: normalize(v) for k, v in row.items()}
                hay = " ".join(cells[column] for _ in [0] if column in cells) if column in cells else " ".join(cells.values())
                if exact_ids and any(e in hay.split() or e in hay for e in exact_ids):
                    results.append((3.0, d.doc_id, i, row))
                    continue
                ct = set(content_tokens(hay))
                qt = content_tokens(q)
                if not qt:
                    continue
                hit = sum(1 for t in qt if t in ct or any(t in c for c in ct if len(t) > 3))
                if hit:
                    results.append((hit / len(qt), d.doc_id, i, row))
        results.sort(key=lambda r: -r[0])
        top = [r for r in results if r[0] >= 0.5][: int(max_rows)] or results[: min(3, int(max_rows))]
        return {
            "query": query,
            "matches": [{"source": f"{doc}#row{i + 1}", "row": row} for _, doc, i, row in top],
            "total_matches": len(results),
        }

    return csv_lookup


# ------------------------------------------------------------------------------ registry
def registry(docs: list[Document] | None = None) -> dict[str, ToolSpec]:
    tables = [d for d in (docs or []) if d.kind == "table"]
    table_names = ", ".join(d.doc_id for d in tables) or "(none)"
    return {
        "csv_lookup": ToolSpec(
            name="csv_lookup",
            description=f"Exact row lookup in tabular documents ({table_names}). Returns matching rows.",
            args={"query": "keywords or an identifier such as a part number", "file": "optional table name", "column": "optional column to search"},
            when_needed="The agent must look up specific records (items, part numbers, prices, stock, rates) in a table/catalogue.",
            signals=["catalog", "catalogue", "part number", "sku", "inventory", "stock", "price list", "lookup", "look up",
                     "spare", "item", "record", "table", "csv", "spreadsheet", "rate card", "listing"],
            requires_table=True,
            fn=make_csv_lookup(tables) if tables else None,
        ),
        "calculator": ToolSpec(
            name="calculator",
            description="Evaluate an arithmetic expression exactly (e.g. '12 * 45.5 * 0.9').",
            args={"expression": "arithmetic expression using + - * / ** ( ) round min max"},
            when_needed="The agent must compute totals, quotes, discounts, pro-rata amounts, conversions or other arithmetic.",
            signals=["calculat", "totals", "order total", "total cost", "discount", "estimate", "compute",
                     "pro-rata", "prorat", "convert", "multiply", "percentage", "work out"],
            fn=calculator,
        ),
        "weather": ToolSpec(
            name="weather",
            description="Current weather and 3-day forecast for a named place (open-meteo, keyless).",
            args={"location": "city or port name"},
            when_needed="The agent must report live weather/sea/wind conditions or forecasts for a location.",
            signals=["weather", "forecast", "wind", "rain", "storm", "sea state", "temperature outside", "meteo", "climate today"],
            fn=weather,
        ),
        "current_date": ToolSpec(
            name="current_date",
            description="Today's date and weekday.",
            args={},
            when_needed="The agent must reason about today's date: deadlines, delivery ETAs, days until/since, ages of records.",
            signals=["today", "deadline", "eta", "delivery date", "arrive by", "days until", "days since", "due date",
                     "current date", "expiry", "expire", "this week", "lead time"],
            fn=current_date,
        ),
    }


def signal_hits(spec: ToolSpec, text: str) -> list[str]:
    t = normalize(text)
    return [s for s in spec.signals if s in t]


def run_tool(specs: dict[str, ToolSpec], name: str, args: dict) -> dict:
    spec = specs.get(name)
    if spec is None or spec.fn is None:
        return {"error": f"tool '{name}' is not available to this agent"}
    try:
        args = args if isinstance(args, dict) else {"query": str(args)}
        clean = {k: v for k, v in args.items() if k in spec.args}
        # small models invent argument names (part_no=..., expr=...): fold them into the primary argument
        primary = next(iter(spec.args), None)
        extra = [str(v) for k, v in args.items() if k not in spec.args and v not in (None, "")]
        if primary and primary not in clean and extra:
            clean[primary] = " ".join(extra)
        return spec.fn(**clean)
    except Exception as e:  # noqa: BLE001
        return {"error": f"{name} failed: {e}"}
