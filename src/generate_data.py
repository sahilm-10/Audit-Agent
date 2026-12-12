"""Synthetic data and PDF invoice generator for Day 1.

Creates:
1. SQLite database (`data/audit.db`) with POs, contract rates, invoice history,
   and an empty `audit_results` table for the LangGraph pipeline and review UI.
2. ~40 varied-layout PDF invoices in `data/pdfs/` using ReportLab.
3. `data/answers.json` containing the ground-truth planted flags per invoice.
"""

from __future__ import annotations

import json
import os
import random
import sqlite3
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas

from src.models import FlagType

VENDORS = [
    {
        "vendor": "Bharat Freight Logistics",
        "item": "Freight Trip - Mumbai to Pune",
        "unit": "trip",
        "rate": Decimal("18500.00"),
    },
    {
        "vendor": "Deccan Cold Storage Pvt Ltd",
        "item": "Warehouse Pallet Storage",
        "unit": "pallet-month",
        "rate": Decimal("1200.00"),
    },
    {
        "vendor": "Kaveri Customs & Clearing",
        "item": "Port Customs Clearance",
        "unit": "shipment",
        "rate": Decimal("9500.00"),
    },
    {
        "vendor": "Sahyadri Fleet Services",
        "item": "20ft Container Linehaul",
        "unit": "trip",
        "rate": Decimal("24000.00"),
    },
]


def init_db(db_path: Path) -> sqlite3.Connection:
    """Create SQLite tables if they do not exist and clear synthetic seed tables."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS purchase_orders (
            po_number TEXT PRIMARY KEY,
            vendor TEXT NOT NULL,
            max_amount TEXT NOT NULL,
            currency TEXT NOT NULL DEFAULT 'INR',
            lines_json TEXT NOT NULL
        )
        """
    )
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS contract_rates (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            vendor TEXT NOT NULL,
            item_description TEXT NOT NULL,
            agreed_unit_price TEXT NOT NULL,
            unit TEXT NOT NULL
        )
        """
    )
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS invoice_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            invoice_no TEXT NOT NULL,
            vendor TEXT NOT NULL,
            invoice_date TEXT NOT NULL,
            total TEXT NOT NULL
        )
        """
    )
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS audit_results (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            invoice_no TEXT NOT NULL,
            vendor TEXT,
            po_number TEXT,
            pdf_path TEXT,
            status TEXT NOT NULL,
            flags_json TEXT NOT NULL,
            audit_note TEXT,
            review_decision TEXT DEFAULT 'PENDING',
            reviewer_comment TEXT,
            extracted_json TEXT,
            tool_calls INTEGER DEFAULT 0,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        )
        """
    )

    cur.execute("DELETE FROM purchase_orders")
    cur.execute("DELETE FROM contract_rates")
    cur.execute("DELETE FROM invoice_history")
    conn.commit()
    return conn


def _draw_invoice_layout_a(pdf_path: Path, inv: dict[str, Any]) -> None:
    """Layout A: Classic corporate top-banner invoice."""
    c = canvas.Canvas(str(pdf_path), pagesize=A4)
    width, height = A4

    c.setFillColor(colors.HexColor("#1E3A5F"))
    c.rect(0, height - 35 * mm, width, 35 * mm, fill=1, stroke=0)
    c.setFillColor(colors.white)
    c.setFont("Helvetica-Bold", 18)
    c.drawString(20 * mm, height - 18 * mm, inv["vendor"])
    c.setFont("Helvetica", 10)
    c.drawString(20 * mm, height - 26 * mm, "TAX INVOICE")

    c.setFillColor(colors.black)
    c.setFont("Helvetica", 10)
    y = height - 50 * mm
    c.drawString(20 * mm, y, f"Invoice No: {inv['invoice_no']}")
    c.drawString(115 * mm, y, f"Invoice Date: {inv['date']}")
    y -= 7 * mm
    c.drawString(20 * mm, y, f"PO Number: {inv['po_number']}")
    c.drawString(115 * mm, y, "Currency: INR")

    y -= 15 * mm
    c.setFillColor(colors.HexColor("#E8EEF5"))
    c.rect(20 * mm, y - 2 * mm, 170 * mm, 8 * mm, fill=1, stroke=0)
    c.setFillColor(colors.black)
    c.setFont("Helvetica-Bold", 9)
    c.drawString(22 * mm, y, "Description")
    c.drawString(105 * mm, y, "Qty")
    c.drawString(130 * mm, y, "Unit Price (INR)")
    c.drawString(165 * mm, y, "Line Total")

    y -= 9 * mm
    c.setFont("Helvetica", 9)
    for line in inv["lines"]:
        c.drawString(22 * mm, y, line["description"])
        c.drawString(105 * mm, y, str(line["quantity"]))
        c.drawString(130 * mm, y, f"{Decimal(line['unit_price']):,.2f}")
        c.drawString(165 * mm, y, f"{Decimal(line['line_total']):,.2f}")
        y -= 7 * mm

    y -= 10 * mm
    c.line(120 * mm, y + 4 * mm, 190 * mm, y + 4 * mm)
    c.drawString(125 * mm, y, "GST (Tax):")
    c.drawString(165 * mm, y, f"INR {Decimal(inv['tax_amount']):,.2f}")
    y -= 7 * mm
    c.setFont("Helvetica-Bold", 11)
    c.drawString(125 * mm, y, "Grand Total:")
    c.drawString(165 * mm, y, f"INR {Decimal(inv['total']):,.2f}")

    c.showPage()
    c.save()


def _draw_invoice_layout_b(pdf_path: Path, inv: dict[str, Any]) -> None:
    """Layout B: Boxed two-column metadata header with grid lines."""
    c = canvas.Canvas(str(pdf_path), pagesize=A4)
    width, height = A4

    c.setFont("Helvetica-Bold", 16)
    c.drawString(20 * mm, height - 22 * mm, f"INVOICE - {inv['vendor']}")

    c.rect(20 * mm, height - 55 * mm, 82 * mm, 24 * mm)
    c.rect(108 * mm, height - 55 * mm, 82 * mm, 24 * mm)

    c.setFont("Helvetica", 9)
    c.drawString(24 * mm, height - 38 * mm, f"Bill From: {inv['vendor']}")
    c.drawString(24 * mm, height - 45 * mm, f"Reference PO: {inv['po_number']}")
    c.drawString(112 * mm, height - 38 * mm, f"Invoice #: {inv['invoice_no']}")
    c.drawString(112 * mm, height - 45 * mm, f"Date: {inv['date']}")

    y = height - 70 * mm
    c.setFont("Helvetica-Bold", 9)
    c.drawString(20 * mm, y, "Item / Service")
    c.drawString(100 * mm, y, "Quantity")
    c.drawString(130 * mm, y, "Rate")
    c.drawString(165 * mm, y, "Amount")
    c.line(20 * mm, y - 2 * mm, 190 * mm, y - 2 * mm)

    y -= 10 * mm
    c.setFont("Helvetica", 9)
    for line in inv["lines"]:
        c.drawString(20 * mm, y, line["description"])
        c.drawString(100 * mm, y, f"{line['quantity']} {line['unit']}")
        c.drawString(130 * mm, y, f"Rs. {Decimal(line['unit_price']):,.2f}")
        c.drawString(165 * mm, y, f"Rs. {Decimal(line['line_total']):,.2f}")
        y -= 8 * mm

    y -= 12 * mm
    c.drawString(130 * mm, y, f"Tax (GST): Rs. {Decimal(inv['tax_amount']):,.2f}")
    y -= 7 * mm
    c.setFont("Helvetica-Bold", 10)
    c.drawString(130 * mm, y, f"Total Due: Rs. {Decimal(inv['total']):,.2f}")

    c.showPage()
    c.save()


def _draw_invoice_layout_c(pdf_path: Path, inv: dict[str, Any]) -> None:
    """Layout C: Minimalist left-accent invoice."""
    c = canvas.Canvas(str(pdf_path), pagesize=A4)
    width, height = A4

    c.setFillColor(colors.HexColor("#2E7D32"))
    c.rect(12 * mm, 20 * mm, 3 * mm, height - 40 * mm, fill=1, stroke=0)
    c.setFillColor(colors.black)

    c.setFont("Helvetica-Bold", 15)
    c.drawString(22 * mm, height - 25 * mm, inv["vendor"])
    c.setFont("Helvetica", 10)
    c.drawString(22 * mm, height - 34 * mm, f"Document: {inv['invoice_no']}  |  Date: {inv['date']}")
    c.drawString(22 * mm, height - 41 * mm, f"Purchase Order: {inv['po_number']}")

    y = height - 60 * mm
    c.setFont("Helvetica-Bold", 10)
    c.drawString(22 * mm, y, "Line Items")
    y -= 8 * mm
    c.setFont("Helvetica", 9)
    for idx, line in enumerate(inv["lines"], start=1):
        c.drawString(
            22 * mm,
            y,
            (
                f"{idx}. {line['description']} — Qty: {line['quantity']} @ "
                f"INR {Decimal(line['unit_price']):,.2f} = INR {Decimal(line['line_total']):,.2f}"
            ),
        )
        y -= 8 * mm

    y -= 10 * mm
    c.drawString(22 * mm, y, f"GST Amount: INR {Decimal(inv['tax_amount']):,.2f}")
    y -= 7 * mm
    c.setFont("Helvetica-Bold", 11)
    c.drawString(22 * mm, y, f"Invoice Total: INR {Decimal(inv['total']):,.2f}")

    c.showPage()
    c.save()


LAYOUT_RENDERERS = [
    _draw_invoice_layout_a,
    _draw_invoice_layout_b,
    _draw_invoice_layout_c,
]


def generate_dataset(
    data_dir: Path = Path("data"),
    seed: int = 42,
) -> dict[str, Any]:
    """Generate SQLite seed records, 40 synthetic invoice PDFs, and answers.json."""
    rng = random.Random(seed)
    pdf_dir = data_dir / "pdfs"
    pdf_dir.mkdir(parents=True, exist_ok=True)
    db_path = data_dir / "audit.db"
    conn = init_db(db_path)
    cur = conn.cursor()

    # 1. Seed contract rates
    for v in VENDORS:
        cur.execute(
            """
            INSERT INTO contract_rates (vendor, item_description, agreed_unit_price, unit)
            VALUES (?, ?, ?, ?)
            """,
            (v["vendor"], v["item"], str(v["rate"]), v["unit"]),
        )

    # 2. Seed POs (including spec's PO-4471)
    pos: list[dict[str, Any]] = [
        {
            "po_number": "PO-4471",
            "vendor": "Bharat Freight Logistics",
            "item": "Freight Trip - Mumbai to Pune",
            "unit": "trip",
            "qty": Decimal("10"),
            "rate": Decimal("18500.00"),
            "max_amount": Decimal("185000.00"),
        }
    ]

    for i in range(1, 15):
        v = VENDORS[i % len(VENDORS)]
        qty = Decimal(rng.randint(5, 25))
        subtotal = qty * v["rate"]
        # Give PO headroom to include 18% GST on clean orders
        max_amount = (subtotal * Decimal("1.18")).quantize(Decimal("0.01"))
        pos.append(
            {
                "po_number": f"PO-{4500 + i}",
                "vendor": v["vendor"],
                "item": v["item"],
                "unit": v["unit"],
                "qty": qty,
                "rate": v["rate"],
                "max_amount": max_amount,
            }
        )

    for po in pos:
        lines_json = json.dumps(
            [
                {
                    "description": po["item"],
                    "quantity": str(po["qty"]),
                    "unit_price": str(po["rate"]),
                    "line_total": str((po["qty"] * po["rate"]).quantize(Decimal("0.01"))),
                    "unit": po["unit"],
                }
            ]
        )
        cur.execute(
            """
            INSERT INTO purchase_orders (po_number, vendor, max_amount, currency, lines_json)
            VALUES (?, ?, ?, 'INR', ?)
            """,
            (po["po_number"], po["vendor"], str(po["max_amount"]), lines_json),
        )

    # 3. Build 40 invoices with deliberate error scenarios
    scenarios: list[str] = (
        ["spec_4471"]
        + ["clean"] * 18
        + ["duplicate"] * 5
        + ["over_po"] * 6
        + ["wrong_price"] * 5
        + ["missing_tax"] * 5
    )
    assert len(scenarios) == 40
    rng.shuffle(scenarios[1:])  # keep spec_4471 as INV-001 for easy demo

    answers: dict[str, Any] = {}
    base_date = date(2026, 10, 1)

    for idx, scenario in enumerate(scenarios, start=1):
        inv_no = f"INV-2026-{idx:03d}"
        inv_date = base_date + timedelta(days=idx)
        po = pos[0] if scenario == "spec_4471" else pos[1 + (idx % (len(pos) - 1))]

        qty = po["qty"]
        unit_price = po["rate"]
        tax_rate = Decimal("0.18")
        planted_flags: list[str] = []

        if scenario == "spec_4471":
            # PO 4471: 10 trips @ 18,500 on PO; invoice @ 19,500, no GST -> 3 flags
            qty = Decimal("10")
            unit_price = Decimal("19500.00")
            tax_rate = Decimal("0.00")
            planted_flags = [
                FlagType.WRONG_UNIT_PRICE.value,
                FlagType.TOTAL_OVER_PO.value,
                FlagType.MISSING_TAX.value,
            ]
        elif scenario == "duplicate":
            cur.execute(
                """
                INSERT INTO invoice_history (invoice_no, vendor, invoice_date, total)
                VALUES (?, ?, ?, ?)
                """,
                (
                    inv_no,
                    po["vendor"],
                    (inv_date - timedelta(days=10)).isoformat(),
                    str(
                        (qty * unit_price * Decimal("1.18")).quantize(Decimal("0.01"))
                    ),
                ),
            )
            planted_flags = [FlagType.DUPLICATE_INVOICE.value]
        elif scenario == "over_po":
            # Exceed PO max_amount without changing unit price
            qty = po["qty"] + Decimal("3")
            planted_flags = [FlagType.TOTAL_OVER_PO.value]
        elif scenario == "wrong_price":
            # Inflate unit price slightly while keeping total within PO max_amount
            qty = max(Decimal("1"), po["qty"] - Decimal("2"))
            unit_price = po["rate"] + Decimal("1000.00")
            planted_flags = [FlagType.WRONG_UNIT_PRICE.value]
            if (qty * unit_price * Decimal("1.18")).quantize(Decimal("0.01")) > po["max_amount"]:
                planted_flags.append(FlagType.TOTAL_OVER_PO.value)
        elif scenario == "missing_tax":
            tax_rate = Decimal("0.00")
            planted_flags = [FlagType.MISSING_TAX.value]

        line_total = (qty * unit_price).quantize(Decimal("0.01"))
        tax_amount = (line_total * tax_rate).quantize(Decimal("0.01"))
        total = (line_total + tax_amount).quantize(Decimal("0.01"))

        inv_payload = {
            "invoice_no": inv_no,
            "vendor": po["vendor"],
            "po_number": po["po_number"],
            "date": inv_date.isoformat(),
            "lines": [
                {
                    "description": po["item"],
                    "quantity": str(qty),
                    "unit_price": str(unit_price),
                    "line_total": str(line_total),
                    "unit": po["unit"],
                }
            ],
            "tax_amount": str(tax_amount),
            "total": str(total),
        }

        pdf_filename = f"{inv_no}.pdf"
        pdf_path = pdf_dir / pdf_filename
        renderer = LAYOUT_RENDERERS[(idx - 1) % len(LAYOUT_RENDERERS)]
        renderer(pdf_path, inv_payload)

        answers[pdf_filename] = {
            "invoice_no": inv_no,
            "vendor": po["vendor"],
            "po_number": po["po_number"],
            "scenario": scenario,
            "planted_flags": sorted(planted_flags),
            "is_clean": len(planted_flags) == 0,
        }

    conn.commit()
    conn.close()

    answers_path = data_dir / "answers.json"
    answers_path.write_text(json.dumps(answers, indent=2), encoding="utf-8")
    return {
        "db_path": str(db_path),
        "pdf_count": len(answers),
        "answers_path": str(answers_path),
    }


if __name__ == "__main__":
    summary = generate_dataset()
    print(json.dumps(summary, indent=2))
