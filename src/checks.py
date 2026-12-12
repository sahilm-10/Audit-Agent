"""Deterministic invoice audit rules.

Design rule: plain Python code makes every audit decision. The LLM never
decides pass/fail—it only extracts structured fields and drafts prose notes
from the flags produced here.
"""

from __future__ import annotations

from decimal import Decimal
from typing import Optional

from langsmith import traceable

from src.models import (
    AuditFlag,
    ContractRate,
    FlagType,
    HistoricalInvoice,
    Invoice,
    PO,
)


def _normalize(text: str) -> str:
    return " ".join(text.lower().strip().split())


def check_duplicate_invoice(
    invoice: Invoice,
    invoice_history: list[HistoricalInvoice],
) -> Optional[AuditFlag]:
    """Flag if this invoice number (for the vendor) already exists in history."""
    inv_no_norm = _normalize(invoice.invoice_no)
    vendor_norm = _normalize(invoice.vendor)

    for prev in invoice_history:
        if (
            _normalize(prev.invoice_no) == inv_no_norm
            and _normalize(prev.vendor) == vendor_norm
        ):
            return AuditFlag(
                flag_type=FlagType.DUPLICATE_INVOICE,
                severity="HIGH",
                message=(
                    f"Duplicate invoice {invoice.invoice_no} for {invoice.vendor}: "
                    f"already recorded on {prev.date} for ₹{prev.total:,.2f}."
                ),
                evidence={
                    "invoice_no": invoice.invoice_no,
                    "previous_date": prev.date.isoformat(),
                    "previous_total": str(prev.total),
                },
            )
    return None


def check_total_over_po(
    invoice: Invoice,
    po: Optional[PO],
) -> Optional[AuditFlag]:
    """Flag if the invoice total exceeds the purchase order's authorized max amount."""
    if po is None:
        return None

    if invoice.total > po.max_amount:
        excess = invoice.total - po.max_amount
        return AuditFlag(
            flag_type=FlagType.TOTAL_OVER_PO,
            severity="HIGH",
            message=(
                f"Invoice total ₹{invoice.total:,.2f} exceeds PO {po.po_number} "
                f"limit of ₹{po.max_amount:,.2f} by ₹{excess:,.2f}."
            ),
            evidence={
                "po_number": po.po_number,
                "invoice_total": str(invoice.total),
                "po_max_amount": str(po.max_amount),
                "excess_amount": str(excess),
            },
        )
    return None


def check_wrong_unit_price(
    invoice: Invoice,
    po: Optional[PO],
    contract_rates: list[ContractRate],
) -> list[AuditFlag]:
    """Flag any line item whose unit price differs from the contract rate or PO line."""
    flags: list[AuditFlag] = []

    rate_map: dict[str, Decimal] = {
        _normalize(r.item_description): r.agreed_unit_price
        for r in contract_rates
        if _normalize(r.vendor) == _normalize(invoice.vendor)
    }

    if po is not None:
        for po_line in po.lines:
            rate_map.setdefault(_normalize(po_line.description), po_line.unit_price)

    for line in invoice.lines:
        desc_key = _normalize(line.description)
        expected_price = rate_map.get(desc_key)
        if expected_price is None:
            continue

        if line.unit_price != expected_price:
            diff = line.unit_price - expected_price
            flags.append(
                AuditFlag(
                    flag_type=FlagType.WRONG_UNIT_PRICE,
                    severity="HIGH",
                    message=(
                        f"Unit price mismatch for '{line.description}': billed "
                        f"₹{line.unit_price:,.2f} vs agreed ₹{expected_price:,.2f} "
                        f"(difference ₹{diff:,.2f})."
                    ),
                    evidence={
                        "description": line.description,
                        "billed_unit_price": str(line.unit_price),
                        "expected_unit_price": str(expected_price),
                        "difference": str(diff),
                    },
                )
            )

    return flags


def check_missing_tax(invoice: Invoice) -> Optional[AuditFlag]:
    """Flag if GST / tax amount is zero or missing."""
    if invoice.tax_amount <= Decimal("0"):
        return AuditFlag(
            flag_type=FlagType.MISSING_TAX,
            severity="MEDIUM",
            message=(
                f"Missing GST/tax on invoice {invoice.invoice_no}: "
                f"tax_amount is ₹{invoice.tax_amount:,.2f}."
            ),
            evidence={
                "invoice_no": invoice.invoice_no,
                "tax_amount": str(invoice.tax_amount),
            },
        )
    return None


@traceable(name="run_all_checks", run_type="tool")
def run_all_checks(
    invoice: Invoice,
    po: Optional[PO],
    contract_rates: list[ContractRate],
    invoice_history: list[HistoricalInvoice],
) -> list[AuditFlag]:
    """Execute all deterministic audit rules and return raised flags."""
    flags: list[AuditFlag] = []

    dup_flag = check_duplicate_invoice(invoice, invoice_history)
    if dup_flag is not None:
        flags.append(dup_flag)

    over_po_flag = check_total_over_po(invoice, po)
    if over_po_flag is not None:
        flags.append(over_po_flag)

    flags.extend(check_wrong_unit_price(invoice, po, contract_rates))

    tax_flag = check_missing_tax(invoice)
    if tax_flag is not None:
        flags.append(tax_flag)

    return flags
