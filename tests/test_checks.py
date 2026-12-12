"""Unit tests for the four deterministic audit rules in ``src/checks.py``."""

from datetime import date
from decimal import Decimal

from src.checks import (
    check_duplicate_invoice,
    check_missing_tax,
    check_total_over_po,
    check_wrong_unit_price,
    run_all_checks,
)
from src.models import (
    ContractRate,
    FlagType,
    HistoricalInvoice,
    Invoice,
    Line,
    PO,
)


def _po_4471() -> PO:
    return PO(
        po_number="PO-4471",
        vendor="Bharat Freight Logistics",
        max_amount=Decimal("185000.00"),
        lines=[
            Line(
                description="Freight Trip - Mumbai to Pune",
                quantity=Decimal("10"),
                unit_price=Decimal("18500.00"),
                line_total=Decimal("185000.00"),
                unit="trip",
            )
        ],
    )


def _contract_rates_bharat() -> list[ContractRate]:
    return [
        ContractRate(
            vendor="Bharat Freight Logistics",
            item_description="Freight Trip - Mumbai to Pune",
            agreed_unit_price=Decimal("18500.00"),
            unit="trip",
        )
    ]


def test_spec_example_po_4471_triggers_three_flags() -> None:
    """Spec example: PO 4471 (10 trips @ 18,500), invoice @ 19,500, no GST -> 3 flags."""
    invoice = Invoice(
        vendor="Bharat Freight Logistics",
        invoice_no="INV-4471-A",
        po_number="PO-4471",
        date=date(2026, 11, 10),
        lines=[
            Line(
                description="Freight Trip - Mumbai to Pune",
                quantity=Decimal("10"),
                unit_price=Decimal("19500.00"),
                line_total=Decimal("195000.00"),
                unit="trip",
            )
        ],
        tax_amount=Decimal("0.00"),
        total=Decimal("195000.00"),
    )

    flags = run_all_checks(
        invoice=invoice,
        po=_po_4471(),
        contract_rates=_contract_rates_bharat(),
        invoice_history=[],
    )
    flag_types = {f.flag_type for f in flags}

    assert len(flags) == 3
    assert flag_types == {
        FlagType.WRONG_UNIT_PRICE,
        FlagType.TOTAL_OVER_PO,
        FlagType.MISSING_TAX,
    }


def test_clean_invoice_triggers_zero_flags() -> None:
    """An invoice matching PO, contract rate, with GST and no duplicate passes cleanly."""
    invoice = Invoice(
        vendor="Bharat Freight Logistics",
        invoice_no="INV-4471-CLEAN",
        po_number="PO-4471",
        date=date(2026, 11, 11),
        lines=[
            Line(
                description="Freight Trip - Mumbai to Pune",
                quantity=Decimal("8"),
                unit_price=Decimal("18500.00"),
                line_total=Decimal("148000.00"),
                unit="trip",
            )
        ],
        tax_amount=Decimal("26640.00"),  # 18% GST
        total=Decimal("174640.00"),
    )

    flags = run_all_checks(
        invoice=invoice,
        po=_po_4471(),
        contract_rates=_contract_rates_bharat(),
        invoice_history=[],
    )
    assert flags == []


def test_check_duplicate_invoice_detects_repeat() -> None:
    invoice = Invoice(
        vendor="Bharat Freight Logistics",
        invoice_no="INV-9001",
        po_number="PO-4471",
        date=date(2026, 11, 12),
        lines=[
            Line(
                description="Freight Trip - Mumbai to Pune",
                quantity=Decimal("5"),
                unit_price=Decimal("18500.00"),
                line_total=Decimal("92500.00"),
            )
        ],
        tax_amount=Decimal("16650.00"),
        total=Decimal("109150.00"),
    )
    history = [
        HistoricalInvoice(
            invoice_no="INV-9001",
            vendor="Bharat Freight Logistics",
            date=date(2026, 11, 1),
            total=Decimal("109150.00"),
        )
    ]

    flag = check_duplicate_invoice(invoice, history)
    assert flag is not None
    assert flag.flag_type == FlagType.DUPLICATE_INVOICE


def test_check_total_over_po_detects_excess() -> None:
    invoice = Invoice(
        vendor="Bharat Freight Logistics",
        invoice_no="INV-9002",
        po_number="PO-4471",
        date=date(2026, 11, 12),
        lines=[
            Line(
                description="Freight Trip - Mumbai to Pune",
                quantity=Decimal("11"),
                unit_price=Decimal("18500.00"),
                line_total=Decimal("203500.00"),
            )
        ],
        tax_amount=Decimal("36630.00"),
        total=Decimal("240130.00"),
    )

    flag = check_total_over_po(invoice, _po_4471())
    assert flag is not None
    assert flag.flag_type == FlagType.TOTAL_OVER_PO


def test_check_wrong_unit_price_detects_mismatch() -> None:
    invoice = Invoice(
        vendor="Bharat Freight Logistics",
        invoice_no="INV-9003",
        po_number="PO-4471",
        date=date(2026, 11, 12),
        lines=[
            Line(
                description="Freight Trip - Mumbai to Pune",
                quantity=Decimal("2"),
                unit_price=Decimal("19000.00"),
                line_total=Decimal("38000.00"),
            )
        ],
        tax_amount=Decimal("6840.00"),
        total=Decimal("44840.00"),
    )

    flags = check_wrong_unit_price(invoice, _po_4471(), _contract_rates_bharat())
    assert len(flags) == 1
    assert flags[0].flag_type == FlagType.WRONG_UNIT_PRICE


def test_check_missing_tax_detects_zero_gst() -> None:
    invoice = Invoice(
        vendor="Bharat Freight Logistics",
        invoice_no="INV-9004",
        po_number="PO-4471",
        date=date(2026, 11, 12),
        lines=[
            Line(
                description="Freight Trip - Mumbai to Pune",
                quantity=Decimal("2"),
                unit_price=Decimal("18500.00"),
                line_total=Decimal("37000.00"),
            )
        ],
        tax_amount=Decimal("0"),
        total=Decimal("37000.00"),
    )

    flag = check_missing_tax(invoice)
    assert flag is not None
    assert flag.flag_type == FlagType.MISSING_TAX
