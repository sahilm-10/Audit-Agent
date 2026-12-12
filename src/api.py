"""FastAPI backend for uploading invoices, running audits, and submitting reviews."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

from src.gl_recon import generate_gl_data, reconcile_gl
from src.graph import audit_invoice
from src.tools import list_audit_results, update_review_decision

app = FastAPI(
    title="Invoice & Expense Audit Agent API",
    version="1.0.0",
    description="Deterministic invoice matching + LangGraph extraction & audit notes.",
)

UPLOAD_DIR = Path("data/uploads")


class ReviewRequest(BaseModel):
    decision: str  # APPROVE or REJECT
    comment: str = ""


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/audit/upload")
async def upload_and_audit(file: UploadFile = File(...)) -> dict:
    """Upload a PDF invoice, run the LangGraph audit pipeline, and return results."""
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    dest = UPLOAD_DIR / Path(file.filename).name
    with dest.open("wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    state = audit_invoice(dest)
    return {
        "audit_id": state.get("audit_id"),
        "status": state.get("status"),
        "review_decision": state.get("review_decision"),
        "tool_calls": state.get("tool_calls", 0),
        "flags": state.get("flags", []),
        "audit_note": state.get("audit_note", ""),
        "extracted_invoice": state.get("invoice"),
    }


@app.get("/audits")
def get_audits(status: Optional[str] = None) -> dict:
    """List persisted audit results, optionally filtered by status (e.g. FLAGGED)."""
    return {"items": list_audit_results(status_filter=status)}


@app.post("/audits/{audit_id}/review")
def submit_review(audit_id: int, body: ReviewRequest) -> dict:
    """Record a human reviewer's APPROVE or REJECT decision."""
    decision = body.decision.strip().upper()
    if decision not in {"APPROVE", "REJECT"}:
        raise HTTPException(status_code=400, detail="decision must be APPROVE or REJECT.")

    updated = update_review_decision(audit_id, decision, body.comment)
    if not updated:
        raise HTTPException(status_code=404, detail=f"Audit ID {audit_id} not found.")
    return {"audit_id": audit_id, "review_decision": decision, "comment": body.comment}


@app.post("/gl-recon/run")
def run_gl_reconciliation() -> dict:
    """Generate synthetic GL/bank files if missing and run pandas reconciliation."""
    data_dir = Path("data")
    ledger_path = data_dir / "gl_ledger.csv"
    bank_path = data_dir / "bank_extract.csv"
    if not ledger_path.exists() or not bank_path.exists():
        generate_gl_data(data_dir=data_dir)
    return reconcile_gl(ledger_path, bank_path)
