"""SQLite data-access helpers and LangChain retrieval tools.

Tools wrapped for LangChain:
- ``lookup_po``
- ``lookup_contract_rate``
- ``check_duplicate``
"""

from __future__ import annotations

import json
import os
import sqlite3
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any, Optional

from langchain_core.tools import tool

from src.models import ContractRate, HistoricalInvoice, Line, PO


def get_db_path() -> Path:
    return Path(os.getenv("DATABASE_PATH", "data/audit.db"))


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(get_db_path())
    conn.row_factory = sqlite3.Row
    return conn


def fetch_po(po_number: Optional[str]) -> Optional[PO]:
    """Load a Purchase Order from SQLite by ``po_number``."""
    if not po_number:
        return None
    with _connect() as conn:
        row = conn.execute(
            "SELECT po_number, vendor, max_amount, currency, lines_json "
            "FROM purchase_orders WHERE UPPER(po_number) = UPPER(?)",
            (po_number.strip(),),
        ).fetchone()
    if row is None:
        return None

    raw_lines = json.loads(row["lines_json"])
    return PO(
        po_number=row["po_number"],
        vendor=row["vendor"],
        max_amount=Decimal(row["max_amount"]),
        currency=row["currency"],
        lines=[Line(**line) for line in raw_lines],
    )


def fetch_contract_rates(vendor: str) -> list[ContractRate]:
    """Load all contract rates for a given vendor."""
    with _connect() as conn:
        rows = conn.execute(
            "SELECT vendor, item_description, agreed_unit_price, unit "
            "FROM contract_rates WHERE LOWER(vendor) = LOWER(?)",
            (vendor.strip(),),
        ).fetchall()
    return [
        ContractRate(
            vendor=r["vendor"],
            item_description=r["item_description"],
            agreed_unit_price=Decimal(r["agreed_unit_price"]),
            unit=r["unit"],
        )
        for r in rows
    ]


def fetch_invoice_history(vendor: str) -> list[HistoricalInvoice]:
    """Load historical invoices for a vendor to support duplicate detection."""
    with _connect() as conn:
        rows = conn.execute(
            "SELECT invoice_no, vendor, invoice_date, total "
            "FROM invoice_history WHERE LOWER(vendor) = LOWER(?)",
            (vendor.strip(),),
        ).fetchall()
    return [
        HistoricalInvoice(
            invoice_no=r["invoice_no"],
            vendor=r["vendor"],
            date=date.fromisoformat(r["invoice_date"]),
            total=Decimal(r["total"]),
        )
        for r in rows
    ]


def save_audit_result(record: dict[str, Any]) -> int:
    """Persist an audit run result to ``audit_results`` and return its row ID."""
    with _connect() as conn:
        cur = conn.execute(
            """
            INSERT INTO audit_results (
                invoice_no, vendor, po_number, pdf_path, status,
                flags_json, audit_note, review_decision, extracted_json, tool_calls
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record.get("invoice_no", "UNKNOWN"),
                record.get("vendor"),
                record.get("po_number"),
                record.get("pdf_path"),
                record["status"],
                json.dumps(record.get("flags", [])),
                record.get("audit_note", ""),
                record.get("review_decision", "PENDING"),
                json.dumps(record.get("extracted_invoice"))
                if record.get("extracted_invoice") is not None
                else None,
                int(record.get("tool_calls", 0)),
            ),
        )
        conn.commit()
        return int(cur.lastrowid)


def list_audit_results(status_filter: Optional[str] = None) -> list[dict[str, Any]]:
    """Return saved audit results ordered newest first."""
    query = "SELECT * FROM audit_results"
    params: tuple[Any, ...] = ()
    if status_filter:
        query += " WHERE status = ?"
        params = (status_filter,)
    query += " ORDER BY id DESC"

    with _connect() as conn:
        rows = conn.execute(query, params).fetchall()
    results: list[dict[str, Any]] = []
    for r in rows:
        item = dict(r)
        item["flags"] = json.loads(item.pop("flags_json") or "[]")
        extracted_raw = item.pop("extracted_json")
        item["extracted_invoice"] = json.loads(extracted_raw) if extracted_raw else None
        results.append(item)
    return results


def update_review_decision(
    audit_id: int,
    decision: str,
    comment: str = "",
) -> bool:
    """Save a human reviewer's APPROVE or REJECT decision."""
    with _connect() as conn:
        cur = conn.execute(
            """
            UPDATE audit_results
            SET review_decision = ?, reviewer_comment = ?
            WHERE id = ?
            """,
            (decision.upper(), comment, audit_id),
        )
        conn.commit()
        return cur.rowcount > 0


# ---------------------------------------------------------------------------
# LangChain Tool Wrappers
# ---------------------------------------------------------------------------


@tool
def lookup_po(po_number: str) -> dict[str, Any]:
    """Look up a Purchase Order by PO number in the SQLite database."""
    po = fetch_po(po_number)
    if po is None:
        return {"found": False, "po_number": po_number}
    return {"found": True, "po": po.model_dump(mode="json")}


@tool
def lookup_contract_rate(vendor: str) -> dict[str, Any]:
    """Look up agreed contract unit rates for a vendor."""
    rates = fetch_contract_rates(vendor)
    return {
        "vendor": vendor,
        "rates": [r.model_dump(mode="json") for r in rates],
    }


@tool
def check_duplicate(vendor: str, invoice_no: str) -> dict[str, Any]:
    """Check whether an invoice number for a vendor already exists in history."""
    history = fetch_invoice_history(vendor)
    matches = [
        h.model_dump(mode="json")
        for h in history
        if h.invoice_no.strip().lower() == invoice_no.strip().lower()
    ]
    return {
        "is_duplicate": len(matches) > 0,
        "matches": matches,
        "history": [h.model_dump(mode="json") for h in history],
    }
