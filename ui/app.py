"""Streamlit human-in-the-loop review screen.

Lists audited invoices, displays the PDF alongside extracted fields and
deterministic flags, lets users audit any of the 40 sample PDFs (or all 40),
and provides Approve / Reject buttons that persist to SQLite.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

# Ensure project root is on sys.path when launched via `streamlit run ui/app.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

# Ensure Streamlit Cloud secrets are available as environment variables
try:
    for _k, _v in st.secrets.items():
        if isinstance(_v, str) and _v.strip():
            os.environ[_k] = _v.strip()
except Exception:
    pass

from src.extract import read_pdf_text
from src.generate_data import generate_dataset
from src.gl_recon import generate_gl_data, propose_break_causes, reconcile_gl
from src.graph import audit_invoice
from src.tools import get_db_path, list_audit_results, update_review_decision

st.set_page_config(page_title="Invoice Audit Review", layout="wide")

# Auto-seed synthetic POs, contract rates, and 40 sample PDFs on fresh cloud deploys
if not get_db_path().exists() or not Path("data/pdfs").exists():
    generate_dataset()

st.title("Invoice & Expense Audit Agent — Review Console")

tab_invoices, tab_gl = st.tabs(["Invoice Audit Review", "GL Reconciliation (Part 2)"])

with tab_invoices:
    with st.sidebar:
        st.header("Run Audit")
        _prov = os.getenv("LLM_PROVIDER", "ollama")
        _mod = os.getenv("OPENAI_MODEL", os.getenv("OLLAMA_MODEL", "qwen2.5:1.5b"))
        _key = os.getenv("OPENAI_API_KEY", "")
        _key_hint = f"{_key[:4]}..." if len(_key) >= 4 else "none"
        _base = os.getenv("OPENAI_BASE_URL", "") or ("https://api.groq.com/openai/v1" if _key.startswith("gsk_") else "default")
        st.caption(f"LLM: `{_prov}` | `{_mod}` | `{_base}` | key `{_key_hint}`")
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

        pdf_dir = Path("data/pdfs")
        sample_files = sorted(p.name for p in pdf_dir.glob("*.pdf"))
        if sample_files:
            chosen_sample = st.selectbox("Select Sample PDF (40 docs)", sample_files, index=0)
            if st.button("Audit Selected Sample", use_container_width=True):
                with st.spinner(f"Auditing {chosen_sample}..."):
                    res = audit_invoice(pdf_dir / chosen_sample)
                st.success(f"{chosen_sample}: {res.get('status')}")
                st.rerun()

            if st.button("Audit All 40 Samples", type="primary", use_container_width=True):
                progress = st.progress(0.0, text="Auditing 40 samples...")
                for idx, fname in enumerate(sample_files, start=1):
                    progress.progress(idx / len(sample_files), text=f"Auditing {fname} ({idx}/{len(sample_files)})")
                    audit_invoice(pdf_dir / fname)
                progress.empty()
                st.success("All 40 samples audited! Select any invoice from the dropdown.")
                st.rerun()

        st.divider()

    status_filter = st.sidebar.selectbox(
        "Filter by status",
        options=["ALL", "FLAGGED", "EXTRACTION_FAILED", "APPROVED"],
        index=0,
    )
    if st.sidebar.button("Clear Audit History", use_container_width=True):
        import sqlite3
        with sqlite3.connect(get_db_path()) as conn:
            conn.execute("DELETE FROM audit_results")
            conn.commit()
        st.rerun()
    query_status = None if status_filter == "ALL" else status_filter
    audits = list_audit_results(status_filter=query_status)

    if not audits:
        st.info(
            "No audit records match this filter yet. Select any sample PDF or click "
            "**Audit All 40 Samples** in the left sidebar to populate the review dropdown."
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
