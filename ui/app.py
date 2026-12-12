"""Streamlit human-in-the-loop review screen.

Lists flagged invoices, displays the PDF alongside extracted fields and
deterministic flags, and provides Approve / Reject buttons that persist to SQLite.
"""

from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

# Ensure project root is on sys.path when launched via `streamlit run ui/app.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import os
import streamlit as st

# Ensure Streamlit Cloud secrets are available as environment variables
try:
    for _k, _v in st.secrets.items():
        if isinstance(_v, str) and _k not in os.environ:
            os.environ[_k] = _v
except Exception:
    pass

from evals.evaluate import compute_metrics
from src.extract import read_pdf_text
from src.generate_data import generate_dataset
from src.gl_recon import generate_gl_data, propose_break_causes, reconcile_gl
from src.graph import audit_invoice
from src.models import FlagType
from src.tools import get_db_path, list_audit_results, update_review_decision

st.set_page_config(page_title="Invoice Audit Review", layout="wide")

# Auto-seed synthetic POs, contract rates, and 40 sample PDFs on fresh cloud deploys
if not get_db_path().exists():
    generate_dataset()

st.title("Invoice & Expense Audit Agent — Review Console")

tab_invoices, tab_eval, tab_gl = st.tabs(
    ["Invoice Audit Review", "Evaluation Scorecard (40 Docs)", "GL Reconciliation (Part 2)"]
)

with tab_invoices:
    with st.sidebar:
        st.header("Run Audit")
        uploaded_pdf = st.file_uploader("Upload Invoice PDF", type=["pdf"])
        if uploaded_pdf is not None and st.button("Audit Uploaded PDF", use_container_width=True):
            upload_dir = Path("data/uploads")
            upload_dir.mkdir(parents=True, exist_ok=True)
            dest = upload_dir / Path(uploaded_pdf.name).name
            dest.write_bytes(uploaded_pdf.getvalue())
            with st.spinner("Running LangGraph audit..."):
                res = audit_invoice(dest)
            st.success(f"Audit complete: {res.get('status')}")
            st.rerun()

        sample_pdf = Path("data/pdfs/INV-2026-001.pdf")
        if sample_pdf.exists() and st.button("Audit Sample INV-2026-001", use_container_width=True):
            with st.spinner("Running LangGraph audit on INV-2026-001..."):
                res = audit_invoice(sample_pdf)
            st.success(f"Audit complete: {res.get('status')}")
            st.rerun()

        st.divider()

    status_filter = st.sidebar.selectbox(
        "Filter by status",
        options=["ALL", "FLAGGED", "EXTRACTION_FAILED", "APPROVED"],
        index=0,
    )
    query_status = None if status_filter == "ALL" else status_filter
    audits = list_audit_results(status_filter=query_status)

    if not audits:
        st.info(
            "No audit records match this filter yet. Click **Audit Sample INV-2026-001** "
            "or upload a PDF in the left sidebar to run an audit."
        )
    else:
        options = {
            f"#{a['id']} | {a['invoice_no']} | {a.get('vendor') or 'Unknown'} | {a['status']} ({a['review_decision']})": a
            for a in audits
        }
        selected_label = st.selectbox("Select an invoice to review", list(options.keys()))
        selected = options[selected_label]

        col_pdf, col_details = st.columns([1, 1])

        with col_pdf:
            st.subheader("Source Invoice PDF")
            pdf_path = Path(selected.get("pdf_path") or "")
            if pdf_path.exists():
                pdf_bytes = pdf_path.read_bytes()
                try:
                    import pypdfium2 as pdfium

                    pdf_doc = pdfium.PdfDocument(pdf_bytes)
                    for page_idx in range(len(pdf_doc)):
                        page = pdf_doc[page_idx]
                        bitmap = page.render(scale=2.0)
                        st.image(
                            bitmap.to_pil(),
                            caption=f"Page {page_idx + 1}",
                            use_container_width=True,
                        )
                except Exception as exc:
                    st.warning(f"Could not render PDF preview: {exc}")
                st.download_button(
                    "Download PDF",
                    data=pdf_bytes,
                    file_name=pdf_path.name,
                    mime="application/pdf",
                )
                with st.expander("Raw Extracted PDF Text"):
                    st.text(read_pdf_text(pdf_path))
            else:
                st.warning(f"PDF file not found at `{pdf_path}`.")

        with col_details:
            st.subheader("Audit Findings & Extracted Fields")
            st.write(
                f"**Status:** `{selected['status']}`  |  "
                f"**Current Decision:** `{selected['review_decision']}`  |  "
                f"**Tool Calls:** `{selected.get('tool_calls', 0)}`"
            )

            st.markdown("#### Deterministic Flags")
            flags = selected.get("flags", [])
            if not flags:
                st.success("No rule violations detected.")
            else:
                for flag in flags:
                    st.error(f"**{flag['flag_type']}** ({flag['severity']}): {flag['message']}")

            st.markdown("#### AI-Drafted Audit Note")
            st.info(selected.get("audit_note") or "No audit note recorded.")

            st.markdown("#### Extracted Invoice JSON")
            if selected.get("extracted_invoice"):
                st.json(selected["extracted_invoice"])
            else:
                st.warning("Structured extraction failed; manual entry required.")

            st.markdown("#### Reviewer Decision")
            comment = st.text_input(
                "Reviewer comment (optional)",
                value=selected.get("reviewer_comment") or "",
                key=f"comment_{selected['id']}",
            )
            btn_approve, btn_reject = st.columns(2)
            with btn_approve:
                if st.button("Approve", type="primary", use_container_width=True):
                    update_review_decision(selected["id"], "APPROVE", comment)
                    st.success("Saved decision: APPROVE")
                    st.rerun()
            with btn_reject:
                if st.button("Reject", type="secondary", use_container_width=True):
                    update_review_decision(selected["id"], "REJECT", comment)
                    st.warning("Saved decision: REJECT")
                    st.rerun()

with tab_eval:
    st.subheader("40-Invoice Evaluation Scorecard (vs `data/answers.json`)")
    answers_path = Path("data/answers.json")
    if not answers_path.exists():
        generate_dataset()

    answers = json.loads(answers_path.read_text(encoding="utf-8"))
    doc_ids = sorted(answers.keys())
    st.write(f"Found **{len(doc_ids)}** synthetic invoice PDFs ready to evaluate.")

    eval_count = st.slider("Number of invoices to evaluate", min_value=5, max_value=len(doc_ids), value=len(doc_ids), step=5)
    if st.button("Run Evaluation", type="primary"):
        selected_docs = doc_ids[:eval_count]
        predictions: dict[str, set[str]] = {}
        ground_truth: dict[str, set[str]] = {}
        total_tool_calls = 0
        extraction_failures = 0

        progress = st.progress(0.0, text="Starting evaluation...")
        pdf_dir = Path("data/pdfs")
        for idx, doc_id in enumerate(selected_docs, start=1):
            progress.progress(idx / len(selected_docs), text=f"Auditing {doc_id} ({idx}/{len(selected_docs)})...")
            state = audit_invoice(pdf_dir / doc_id)
            if state.get("extraction_failed"):
                extraction_failures += 1
            total_tool_calls += int(state.get("tool_calls", 0))
            predictions[doc_id] = {f["flag_type"] for f in state.get("flags", [])}
            ground_truth[doc_id] = set(answers[doc_id]["planted_flags"])

        progress.empty()
        per_flag = compute_metrics(predictions, ground_truth, [f.value for f in FlagType])
        st.session_state["eval_report"] = {
            "invoices_evaluated": len(selected_docs),
            "extraction_failures": extraction_failures,
            "avg_tool_calls": round(total_tool_calls / len(selected_docs), 2),
            "per_flag": per_flag,
        }
        st.success("Evaluation complete! Switch to 'Invoice Audit Review' tab to inspect all audited invoices.")

    if "eval_report" in st.session_state:
        rep = st.session_state["eval_report"]
        m1, m2, m3 = st.columns(3)
        m1.metric("Invoices Evaluated", rep["invoices_evaluated"])
        m2.metric("Extraction Failures", rep["extraction_failures"])
        m3.metric("Avg Tool Calls / Invoice", rep["avg_tool_calls"])

        rows = [
            {"Flag Type": k, **v}
            for k, v in rep["per_flag"].items()
        ]
        st.dataframe(rows, use_container_width=True)


with tab_gl:
    st.subheader("General Ledger vs Bank Extract Reconciliation")
    if st.button("Generate & Reconcile Synthetic GL Data"):
        data_dir = Path("data")
        generate_gl_data(data_dir=data_dir)
        recon = reconcile_gl(data_dir / "gl_ledger.csv", data_dir / "bank_extract.csv")
        recon_with_causes = propose_break_causes(recon)
        st.session_state["gl_recon"] = recon_with_causes

    if "gl_recon" in st.session_state:
        recon = st.session_state["gl_recon"]
        st.json(recon["summary"])
        st.dataframe(recon["breaks"], use_container_width=True)
