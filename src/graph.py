"""LangGraph invoice audit workflow.

Flow:
    extract -> match_po -> run_checks -> draft_note -> review_if_flagged -> save
(If extraction fails after retry, routes directly to review_if_flagged -> save.)
"""

from __future__ import annotations

import os
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any, Optional, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, StateGraph
from langsmith import traceable

from src.checks import run_all_checks
from src.extract import extract_invoice_from_pdf, get_llm
from src.models import (
    AuditFlag,
    ContractRate,
    HistoricalInvoice,
    Invoice,
    PO,
)
from src.tools import (
    check_duplicate,
    lookup_contract_rate,
    lookup_po,
    save_audit_result,
)

load_dotenv()


class AuditState(TypedDict, total=False):
    pdf_path: str
    invoice: Optional[dict[str, Any]]
    extraction_failed: bool
    extraction_attempts: int
    extraction_error: Optional[str]
    po: Optional[dict[str, Any]]
    contract_rates: list[dict[str, Any]]
    invoice_history: list[dict[str, Any]]
    tool_calls: int
    flags: list[dict[str, Any]]
    audit_note: str
    status: str
    review_decision: str
    audit_id: int


def extract_node(state: AuditState) -> dict[str, Any]:
    """Node 1: Extract structured Invoice fields from the PDF using the LLM."""
    result = extract_invoice_from_pdf(Path(state["pdf_path"]), max_retries=1)
    if result.failed or result.invoice is None:
        return {
            "invoice": None,
            "extraction_failed": True,
            "extraction_attempts": result.attempts,
            "extraction_error": result.error,
            "flags": [],
            "tool_calls": 0,
            "audit_note": (
                f"Automatic extraction failed after {result.attempts} attempts "
                f"({result.error}). Routed to human review."
            ),
        }
    return {
        "invoice": result.invoice.model_dump(mode="json"),
        "extraction_failed": False,
        "extraction_attempts": result.attempts,
        "extraction_error": None,
        "tool_calls": 0,
    }


def match_po_node(state: AuditState) -> dict[str, Any]:
    """Node 2: Retrieve PO, contract rates, and history via LangChain tools."""
    inv = state["invoice"]
    assert inv is not None
    calls = state.get("tool_calls", 0)

    po_data: Optional[dict[str, Any]] = None
    if inv.get("po_number"):
        po_res = lookup_po.invoke({"po_number": inv["po_number"]})
        calls += 1
        if po_res.get("found"):
            po_data = po_res["po"]

    rate_res = lookup_contract_rate.invoke({"vendor": inv["vendor"]})
    calls += 1

    dup_res = check_duplicate.invoke(
        {"vendor": inv["vendor"], "invoice_no": inv["invoice_no"]}
    )
    calls += 1

    return {
        "po": po_data,
        "contract_rates": rate_res.get("rates", []),
        "invoice_history": dup_res.get("history", []),
        "tool_calls": calls,
    }


def run_checks_node(state: AuditState) -> dict[str, Any]:
    """Node 3: Run deterministic Python audit rules (NO LLM decisions)."""
    inv = Invoice.model_validate(state["invoice"])
    po = PO.model_validate(state["po"]) if state.get("po") else None
    rates = [ContractRate.model_validate(r) for r in state.get("contract_rates", [])]
    history = [
        HistoricalInvoice(
            invoice_no=h["invoice_no"],
            vendor=h["vendor"],
            date=date.fromisoformat(h["date"]),
            total=Decimal(str(h["total"])),
        )
        for h in state.get("invoice_history", [])
    ]

    flags: list[AuditFlag] = run_all_checks(
        invoice=inv,
        po=po,
        contract_rates=rates,
        invoice_history=history,
    )
    return {"flags": [f.model_dump(mode="json") for f in flags]}


def draft_note_node(state: AuditState) -> dict[str, Any]:
    """Node 4: The ONLY place the LLM writes prose—summarizing flags & evidence."""
    flags = state.get("flags", [])
    if not flags:
        return {"audit_note": "Clean invoice: all deterministic PO, rate, tax, and duplicate checks passed."}

    inv = state["invoice"]
    assert inv is not None

    system_prompt = (
        "You are an accounts payable audit assistant. "
        "Write a concise 2-4 sentence audit note for a human reviewer explaining "
        "the exact rule violations found by the system. Cite the exact rupee amounts, "
        "PO number, and invoice number from the evidence. Do not invent any new flags."
    )
    human_prompt = (
        f"Invoice: {inv['invoice_no']} | Vendor: {inv['vendor']} | "
        f"PO: {inv.get('po_number')} | Total: INR {inv['total']}\n\n"
        f"Flags and evidence:\n{flags}"
    )

    try:
        llm = get_llm(temperature=0.0)
        response = llm.invoke(
            [SystemMessage(content=system_prompt), HumanMessage(content=human_prompt)]
        )
        note = str(response.content).strip()
    except Exception:
        note = " | ".join(f["message"] for f in flags)

    return {"audit_note": note}


def review_if_flagged_node(state: AuditState) -> dict[str, Any]:
    """Node 5: Route flagged or failed-extraction invoices to human review."""
    if state.get("extraction_failed"):
        return {"status": "EXTRACTION_FAILED", "review_decision": "PENDING"}
    if state.get("flags"):
        return {"status": "FLAGGED", "review_decision": "PENDING"}
    return {"status": "APPROVED", "review_decision": "AUTO_APPROVED"}


def save_node(state: AuditState) -> dict[str, Any]:
    """Node 6: Save the audit result to SQLite."""
    inv = state.get("invoice") or {}
    audit_id = save_audit_result(
        {
            "invoice_no": inv.get("invoice_no", Path(state["pdf_path"]).stem),
            "vendor": inv.get("vendor"),
            "po_number": inv.get("po_number"),
            "pdf_path": state["pdf_path"],
            "status": state["status"],
            "flags": state.get("flags", []),
            "audit_note": state.get("audit_note", ""),
            "review_decision": state.get("review_decision", "PENDING"),
            "extracted_invoice": inv if inv else None,
            "tool_calls": state.get("tool_calls", 0),
        }
    )
    return {"audit_id": audit_id}


def _route_after_extract(state: AuditState) -> str:
    if state.get("extraction_failed"):
        return "review_if_flagged"
    return "match_po"


def build_audit_graph():
    """Compile and return the LangGraph invoice audit StateGraph."""
    graph = StateGraph(AuditState)
    graph.add_node("extract", extract_node)
    graph.add_node("match_po", match_po_node)
    graph.add_node("run_checks", run_checks_node)
    graph.add_node("draft_note", draft_note_node)
    graph.add_node("review_if_flagged", review_if_flagged_node)
    graph.add_node("save", save_node)

    graph.set_entry_point("extract")
    graph.add_conditional_edges(
        "extract",
        _route_after_extract,
        {"match_po": "match_po", "review_if_flagged": "review_if_flagged"},
    )
    graph.add_edge("match_po", "run_checks")
    graph.add_edge("run_checks", "draft_note")
    graph.add_edge("draft_note", "review_if_flagged")
    graph.add_edge("review_if_flagged", "save")
    graph.add_edge("save", END)

    return graph.compile()


@traceable(name="audit_invoice", run_type="chain")
def audit_invoice(pdf_path: str | Path) -> AuditState:
    """Run the full LangGraph audit pipeline on a single invoice PDF."""
    app = build_audit_graph()
    metadata = {
        "agent_id": os.getenv("LANGSMITH_AGENT_ID", "audit-agent"),
        "environment": os.getenv("LANGSMITH_AGENT_ENVIRONMENT", "local"),
        "pdf_filename": Path(pdf_path).name,
    }
    tags = [
        os.getenv("LANGSMITH_AGENT_ID", "audit-agent"),
        os.getenv("LANGSMITH_AGENT_ENVIRONMENT", "local"),
    ]
    return app.invoke(
        {"pdf_path": str(pdf_path)},
        config={"metadata": metadata, "tags": tags},
    )


if __name__ == "__main__":
    sample_pdf = Path("data/pdfs/INV-2026-001.pdf")
    if sample_pdf.exists():
        res = audit_invoice(sample_pdf)
        print("Status:", res.get("status"))
        print("Tool calls:", res.get("tool_calls"))
        print("Flags:", res.get("flags"))
        print("Audit note:", res.get("audit_note"))
    else:
        print("Run `python -m src.generate_data` first to create sample PDFs.")
