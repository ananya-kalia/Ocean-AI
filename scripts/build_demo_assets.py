"""Builds the demo document folders from the committed sources.

  - demos/*/source/*.md  (LLM-synthesised policy text, see demos/*/SYNTHESIS.md)  -> demos/*/docs/*.pdf
  - demos/ship_spares/docs/spares_catalogue.csv (generated here, seeded, from a parts list)
  - demos/hr_policy/docs_v2/  (a deliberately edited copy of the HR docs, for regression mode)

Run:  python scripts/build_demo_assets.py
"""
from __future__ import annotations

import csv
import random
import re
import shutil
from pathlib import Path

from fpdf import FPDF

ROOT = Path(__file__).resolve().parent.parent


def md_to_pdf(src: Path, dst: Path) -> None:
    pdf = FPDF(format="A4")
    pdf.set_auto_page_break(True, margin=18)
    pdf.set_margins(20, 18, 20)
    pdf.add_page()
    for line in src.read_text(encoding="utf-8").splitlines():
        line = line.rstrip()
        if not line:
            pdf.ln(3)
            continue
        if line.startswith("# "):
            pdf.set_font("Helvetica", "B", 15)
            pdf.multi_cell(0, 7, line[2:], new_x="LMARGIN", new_y="NEXT")
            pdf.ln(1)
        elif line.startswith("## "):
            pdf.ln(2)
            pdf.set_font("Helvetica", "B", 12)
            pdf.multi_cell(0, 6, line[3:], new_x="LMARGIN", new_y="NEXT")
        else:
            pdf.set_font("Helvetica", "", 10.5)
            pdf.multi_cell(0, 5.2, line, new_x="LMARGIN", new_y="NEXT")
    dst.parent.mkdir(parents=True, exist_ok=True)
    pdf.output(str(dst))


# (description, category, engines, supplier prefix, base price, critical)
PARTS = [
    ("Fuel injector nozzle", "Fuel system", "MAN B&W 6S50MC-C", "PMP", 1450, "yes"),
    ("Fuel injector complete assembly", "Fuel system", "MAN B&W 6S50MC-C", "PMP", 6200, "yes"),
    ("Fuel pump plunger and barrel", "Fuel system", "MAN B&W 6S50MC-C", "PMP", 3900, "yes"),
    ("Fuel injector nozzle", "Fuel system", "Wartsila 6L32", "AES", 980, "yes"),
    ("Fuel injection pump element", "Fuel system", "Wartsila 6L32", "AES", 2750, "yes"),
    ("Fuel injector nozzle", "Fuel system", "Yanmar 6EY18", "AES", 410, "no"),
    ("Cylinder liner O-ring kit", "Cylinder unit", "MAN B&W 6S50MC-C", "PMP", 320, "yes"),
    ("Cylinder liner", "Cylinder unit", "MAN B&W 6S50MC-C", "PMP", 18500, "yes"),
    ("Piston ring set", "Cylinder unit", "MAN B&W 6S50MC-C", "PMP", 2100, "yes"),
    ("Piston crown", "Cylinder unit", "MAN B&W 6S50MC-C", "PMP", 14200, "yes"),
    ("Cylinder head gasket", "Cylinder unit", "Wartsila 6L32", "AES", 185, "no"),
    ("Piston ring set", "Cylinder unit", "Wartsila 6L32", "AES", 1350, "yes"),
    ("Cylinder liner O-ring kit", "Cylinder unit", "Wartsila 6L32", "AES", 240, "yes"),
    ("Piston ring set", "Cylinder unit", "Yanmar 6EY18", "AES", 620, "no"),
    ("Exhaust valve spindle", "Exhaust system", "MAN B&W 6S50MC-C", "PMP", 5600, "yes"),
    ("Exhaust valve seat", "Exhaust system", "MAN B&W 6S50MC-C", "PMP", 2900, "yes"),
    ("Exhaust valve complete (exchange)", "Exhaust system", "Wartsila 6L32", "AES", 4300, "yes"),
    ("Inlet valve", "Exhaust system", "Wartsila 6L32", "AES", 690, "no"),
    ("Turbocharger bearing set", "Turbocharger", "ABB TPL 73", "PMP", 7800, "yes"),
    ("Turbocharger nozzle ring", "Turbocharger", "ABB TPL 73", "PMP", 9400, "yes"),
    ("Turbocharger air filter silencer element", "Turbocharger", "ABB TPL 73", "PMP", 560, "no"),
    ("Turbocharger bearing set", "Turbocharger", "MAN NR24/S", "AES", 3100, "yes"),
    ("Main bearing shell (lower)", "Bearings", "MAN B&W 6S50MC-C", "PMP", 4800, "yes"),
    ("Crosshead bearing shell", "Bearings", "MAN B&W 6S50MC-C", "PMP", 5200, "yes"),
    ("Connecting rod bearing shell pair", "Bearings", "Wartsila 6L32", "AES", 1150, "yes"),
    ("Main bearing shell pair", "Bearings", "Yanmar 6EY18", "AES", 480, "no"),
    ("Lube oil filter element", "Filters", "MAN B&W 6S50MC-C", "PMP", 95, "no"),
    ("Fuel oil filter element", "Filters", "MAN B&W 6S50MC-C", "PMP", 120, "no"),
    ("Lube oil filter element", "Filters", "Wartsila 6L32", "AES", 78, "no"),
    ("Fuel oil filter element", "Filters", "Wartsila 6L32", "AES", 88, "no"),
    ("Lube oil filter cartridge", "Filters", "Yanmar 6EY18", "AES", 42, "no"),
    ("Jacket water pump mechanical seal", "Cooling", "MAN B&W 6S50MC-C", "PMP", 870, "no"),
    ("Jacket water cooler plate gasket set", "Cooling", "Alfa Laval M10", "PMP", 1240, "no"),
    ("Sea water pump impeller", "Cooling", "Wartsila 6L32", "AES", 640, "no"),
    ("Thermostatic valve element", "Cooling", "Wartsila 6L32", "AES", 410, "no"),
    ("Starting air valve", "Starting air", "MAN B&W 6S50MC-C", "PMP", 2350, "yes"),
    ("Starting air distributor overhaul kit", "Starting air", "MAN B&W 6S50MC-C", "PMP", 1680, "yes"),
    ("Air compressor valve kit", "Starting air", "Sperre HV2/200", "AES", 520, "no"),
    ("Governor actuator", "Control", "Woodward UG-40", "PMP", 8900, "yes"),
    ("Speed pickup sensor", "Control", "Woodward UG-40", "PMP", 260, "no"),
    ("Exhaust gas temperature sensor", "Control", "Wartsila 6L32", "AES", 210, "no"),
    ("Purifier bowl seal ring kit", "Separators", "Alfa Laval S-series", "PMP", 310, "no"),
    ("Purifier gravity disc set", "Separators", "Alfa Laval S-series", "PMP", 450, "no"),
    ("Steering gear hydraulic pump seal kit", "Steering", "Rolls-Royce SR642", "PMP", 1150, "yes"),
    ("Emergency generator starter motor", "Emergency generator", "Cummins 6CTA8.3", "AES", 1890, "yes"),
    ("Emergency generator fuel filter", "Emergency generator", "Cummins 6CTA8.3", "AES", 36, "no"),
    ("Fire pump mechanical seal", "Fire-fighting", "Azcue CA-50", "AES", 690, "yes"),
    ("Oily water separator coalescer element", "Pollution prevention", "RWO SKIT/S 2.5", "PMP", 780, "no"),
]


def build_catalogue(dst: Path, seed: int = 11) -> None:
    rng = random.Random(seed)
    rows = []
    counters = {"PMP": 4100, "AES": 7200}
    for desc, cat, eng, sup, base, crit in PARTS:
        counters[sup] += rng.choice([3, 7, 11, 13])
        price = round(base * rng.uniform(0.92, 1.08), 2)
        lead = rng.choice([5, 7, 10, 14, 21, 28, 35, 42]) if base > 1000 else rng.choice([3, 5, 7, 10, 14])
        stock = rng.choice([0, 0, 1, 2, 3, 4, 6, 8, 12, 20, 35]) if base > 1000 else rng.choice([0, 5, 10, 24, 40, 60])
        moq = 1 if base > 300 else rng.choice([2, 4, 6, 10])
        rows.append({
            "part_no": f"{sup}-{counters[sup]}",
            "description": desc,
            "category": cat,
            "compatible_engine": eng,
            "supplier": "Poseidon Marine Parts" if sup == "PMP" else "Aegean Engine Supply",
            "unit_price_usd": f"{price:.2f}",
            "stock_qty": stock,
            "lead_time_days": lead,
            "min_order_qty": moq,
            "class_critical": crit,
        })
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


# edits that turn the HR documents into "v2" (regression demo)
HR_V2_EDITS = {
    "leave_policy.md": [
        ("entitled to 24 working days of paid annual leave", "entitled to 26 working days of paid annual leave"),
        ("A maximum of 5 unused annual leave days", "A maximum of 8 unused annual leave days"),
        ("entitled to 10 working days of paid paternity leave", "entitled to 15 working days of paid paternity leave"),
        ("Version 3.2 | Effective 1 April 2025", "Version 4.0 | Effective 1 January 2026"),
    ],
    "travel_expense_policy.md": [
        ("USD 45 per day for domestic travel and USD 70 per day for international travel",
         "USD 50 per day for domestic travel and USD 80 per day for international travel"),
        ("up to USD 180 per night", "up to USD 200 per night"),
    ],
    "remote_work_and_conduct.md": [
        ("work from home for up to 2 days per week", "work from home for up to 3 days per week"),
    ],
}
HR_V2_DROP_SECTION = ("travel_expense_policy.md", "## 9. Travel Advances and Corporate Cards")


def main() -> None:
    hr = ROOT / "demos" / "hr_policy"
    for src in sorted((hr / "source").glob("*.md")):
        md_to_pdf(src, hr / "docs" / (src.stem + ".pdf"))
    # v2 for regression
    tmp = hr / "source_v2"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()
    for src in sorted((hr / "source").glob("*.md")):
        text = src.read_text(encoding="utf-8")
        for old, new in HR_V2_EDITS.get(src.name, []):
            assert old in text, (src.name, old)
            text = text.replace(old, new)
        if src.name == HR_V2_DROP_SECTION[0]:
            text = re.sub(re.escape(HR_V2_DROP_SECTION[1]) + r".*?(?=\n## )", "", text, flags=re.S)
        (tmp / src.name).write_text(text, encoding="utf-8")
        md_to_pdf(tmp / src.name, hr / "docs_v2" / (src.stem + ".pdf"))

    sp = ROOT / "demos" / "ship_spares"
    for src in sorted((sp / "source").glob("*.md")):
        md_to_pdf(src, sp / "docs" / (src.stem + ".pdf"))
    build_catalogue(sp / "docs" / "spares_catalogue.csv")
    print("demo assets built")


if __name__ == "__main__":
    main()
