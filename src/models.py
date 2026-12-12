"""Pydantic data models for the Invoice and Expense Audit Agent.

All monetary values use ``Decimal`` (never ``float``) to avoid floating-point
rounding errors on rupee amounts.
"""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field, field_validator


class FlagType(str, Enum):
    """Canonical deterministic audit flag types."""

    DUPLICATE_INVOICE = "DUPLICATE_INVOICE"
    TOTAL_OVER_PO = "TOTAL_OVER_PO"
    WRONG_UNIT_PRICE = "WRONG_UNIT_PRICE"
    MISSING_TAX = "MISSING_TAX"


class Line(BaseModel):
    """Single line item on an invoice or purchase order."""

    description: str = Field(..., min_length=1)
    quantity: Decimal = Field(..., gt=Decimal("0"))
    unit_price: Decimal = Field(..., ge=Decimal("0"))
    line_total: Decimal = Field(..., ge=Decimal("0"))
    unit: str = Field(default="trip")

    @field_validator("quantity", "unit_price", "line_total", mode="before")
    @classmethod
    def _coerce_decimal(cls, value: Any) -> Decimal:
        if isinstance(value, Decimal):
            return value
        if isinstance(value, float):
            # Convert via str so binary float representation doesn't leak precision.
            return Decimal(str(value))
        return Decimal(str(value).replace(",", "").strip())


class Invoice(BaseModel):
    """Structured representation of an extracted vendor invoice."""

    vendor: str = Field(..., min_length=1)
    invoice_no: str = Field(..., min_length=1)
    po_number: Optional[str] = Field(default=None)
    date: date
    lines: list[Line] = Field(..., min_length=1)
    tax_amount: Decimal = Field(..., ge=Decimal("0"))
    total: Decimal = Field(..., ge=Decimal("0"))

    @field_validator("tax_amount", "total", mode="before")
    @classmethod
    def _coerce_decimal(cls, value: Any) -> Decimal:
        if isinstance(value, Decimal):
            return value
        if isinstance(value, float):
            return Decimal(str(value))
        return Decimal(str(value).replace(",", "").strip())


class PO(BaseModel):
    """Purchase Order record stored in SQLite."""

    po_number: str = Field(..., min_length=1)
    vendor: str = Field(..., min_length=1)
    max_amount: Decimal = Field(..., gt=Decimal("0"))
    lines: list[Line] = Field(..., min_length=1)
    currency: str = Field(default="INR")

    @field_validator("max_amount", mode="before")
    @classmethod
    def _coerce_decimal(cls, value: Any) -> Decimal:
        if isinstance(value, Decimal):
            return value
        if isinstance(value, float):
            return Decimal(str(value))
        return Decimal(str(value).replace(",", "").strip())


class ContractRate(BaseModel):
    """Agreed unit price for a vendor and service/item description."""

    vendor: str = Field(..., min_length=1)
    item_description: str = Field(..., min_length=1)
    agreed_unit_price: Decimal = Field(..., gt=Decimal("0"))
    unit: str = Field(default="trip")

    @field_validator("agreed_unit_price", mode="before")
    @classmethod
    def _coerce_decimal(cls, value: Any) -> Decimal:
        if isinstance(value, Decimal):
            return value
        if isinstance(value, float):
            return Decimal(str(value))
        return Decimal(str(value).replace(",", "").strip())


class HistoricalInvoice(BaseModel):
    """Previously processed invoice record used for duplicate detection."""

    invoice_no: str
    vendor: str
    date: date
    total: Decimal


class AuditFlag(BaseModel):
    """A single deterministic rule violation raised by ``checks.py``."""

    flag_type: FlagType
    severity: str = Field(default="HIGH")
    message: str
    evidence: dict[str, Any] = Field(default_factory=dict)
