# Complete Project Deep-Dive (Layman's Guide to Every File, Flow & Calculation)

This document explains **everything** in this repository—how data flows from start to finish, how every rupee calculation is performed, what every file and function does, and how the infrastructure works—in plain, everyday language.

---

## 1. The Big Picture & The Golden Rule

Think of a company that hires trucks, warehouses, and customs brokers. Before the Accounts Payable (AP) team pays a vendor's PDF bill, someone has to check:
1. *Did we actually order this?* (Check the Purchase Order / PO)
2. *Are they charging the price we agreed on?* (Check the Contract Rate)
3. *Did we already pay this exact invoice earlier?* (Check Invoice History)
4. *Did they include GST/tax?* (Check `tax_amount`)

Doing this by hand for hundreds of PDFs is slow and error-prone.

### The Golden Rule: **AI Reads and Writes; Python Code Decides**
- **What the AI (LLM) does:**
  1. Reads messy PDF text and fills out a strict JSON form (`extract.py`).
  2. Writes a short English summary note explaining any problems the code found (`draft_note_node` in `graph.py`).
  3. (Part 2) Suggests a likely reason for bank/ledger mismatches (`propose_break_causes` in `gl_recon.py`).
- **What the AI NEVER does:**
  - It **never** compares rupee amounts, **never** decides pass/fail, and **never** invents audit flags. Plain Python code (`checks.py` and `gl_recon.py`) makes every single decision.

### Why `Decimal` Instead of `float` for Money?
In Python, normal decimal numbers (`float`) are stored in binary, which causes tiny rounding bugs (for example, `0.1 + 0.2` in Python `float` equals `0.30000000000000004`). On financial invoices, even a 1-paisa drift breaks exact comparisons (`185000.00 == 185000.00`).
Therefore, **every rupee amount and quantity** in this project uses Python's `decimal.Decimal` (exact base-10 arithmetic) and `.quantize(Decimal("0.01"))` to round cleanly to 2 decimal places (paise).

---

## 2. Step-by-Step Lifecycle of One Invoice (`INV-2026-001.pdf`)

Let's trace the exact journey of `data/pdfs/INV-2026-001.pdf` (the `PO-4471` example from the spec) when you run `python -m src.graph`:

1. **Input**: `audit_invoice("data/pdfs/INV-2026-001.pdf")` starts the LangGraph `StateGraph` with `state = {"pdf_path": "data/pdfs/INV-2026-001.pdf"}`.
2. **Step 1 — `extract_node` (`src/extract.py`)**:
   - `read_pdf_text()` checks `PDF_EXTRACTOR=auto`. If Azure Document Intelligence keys exist in `.env`, it calls Azure F0 (`prebuilt-layout`); otherwise it uses local `pdfplumber` to extract the raw text from the PDF pages.
   - `extract_invoice_from_pdf()` sends that raw text to the local free Ollama model (`qwen2.5:1.5b` at `http://localhost:11434/v1`) asking for JSON matching the `Invoice` schema.
   - `Invoice.model_validate_json()` checks that `vendor`, `invoice_no`, `date`, `lines`, `tax_amount`, and `total` are valid types (`Decimal`, `date`, non-empty strings).
   - **If validation fails:** It retries **once** (`max_retries=1`) with the validation error message. If it fails a second time, it sets `extraction_failed = True` and skips straight to `review_if_flagged_node` so a human handles it.
3. **Step 2 — `match_po_node` (`src/tools.py`)**:
   - Calls 3 LangChain `@tool` functions against `data/audit.db` and increments `tool_calls` by 1 for each call:
     1. `lookup_po("PO-4471")` -> returns PO limit `185000.00` and PO line (`10 trips @ 18500.00`).
     2. `lookup_contract_rate("Bharat Freight Logistics")` -> returns agreed rate `18500.00`.
     3. `check_duplicate("Bharat Freight Logistics", "INV-2026-001")` -> returns past invoices for this vendor.
   - Total `tool_calls` = `3` (or `2` if the invoice had no `po_number`).
4. **Step 3 — `run_checks_node` (`src/checks.py`)**:
   - Reconstructs Pydantic objects (`Invoice`, `PO`, `ContractRate`, `HistoricalInvoice`) from `state`.
   - Calls `run_all_checks()` (100% plain Python):
     - `check_duplicate_invoice`: Not in `invoice_history` -> **Pass**.
     - `check_total_over_po`: `195000.00 > 185000.00` -> **Flag `TOTAL_OVER_PO`** (`excess = 10000.00`).
     - `check_wrong_unit_price`: `19500.00 != 18500.00` -> **Flag `WRONG_UNIT_PRICE`** (`diff = 1000.00`).
     - `check_missing_tax`: `0.00 <= 0` -> **Flag `MISSING_TAX`**.
5. **Step 4 — `draft_note_node` (`src/graph.py`)**:
   - If `flags` is empty, it returns a fixed string without calling the LLM.
   - Since 3 flags were raised, it sends the invoice summary + the 3 flag dictionaries to the LLM and asks for a 2–4 sentence note citing the exact rupee amounts. (If the LLM call errors out offline, it falls back to joining the flag messages with ` | `.)
6. **Step 5 — `review_if_flagged_node` (`src/graph.py`)**:
   - `extraction_failed` is False, `flags` is non-empty -> sets `status = "FLAGGED"` and `review_decision = "PENDING"`.
   - (If `flags` were empty -> `status = "APPROVED"` and `review_decision = "AUTO_APPROVED"`.)
7. **Step 6 — `save_node` (`src/tools.py`)**:
   - Inserts a row into SQLite `audit_results` with `flags_json`, `audit_note`, `extracted_json`, `tool_calls`, and `review_decision = "PENDING"`.
8. **Step 7 — Human Review (`ui/app.py` or `src/api.py`)**:
   - A reviewer opens Streamlit (`streamlit run ui/app.py`), sees the PDF on the left and the 3 flags + AI note + JSON on the right, and clicks **Approve** or **Reject**, updating `review_decision` and `reviewer_comment` in SQLite.

---

## 3. File-by-File & Function-by-Function Reference

### `src/models.py` — Data Shapes & Money Validators
Defines the strict "forms" (Pydantic models) that data must match before any check runs:
- **`FlagType(str, Enum)`**: The 4 allowed flag codes: `DUPLICATE_INVOICE`, `TOTAL_OVER_PO`, `WRONG_UNIT_PRICE`, `MISSING_TAX`.
- **`Line`**: `description` (non-empty string), `quantity` (`> 0`), `unit_price` (`>= 0`), `line_total` (`>= 0`), `unit` (default `"trip"`).
- **`Invoice`**: `vendor`, `invoice_no`, `po_number` (optional), `date` (`YYYY-MM-DD`), `lines` (at least 1 `Line`), `tax_amount` (`>= 0`), `total` (`>= 0`).
- **`PO`**: `po_number`, `vendor`, `max_amount` (`> 0`), `lines`, `currency` (default `"INR"`).
- **`ContractRate`**: `vendor`, `item_description`, `agreed_unit_price` (`> 0`), `unit`.
- **`HistoricalInvoice`**: `invoice_no`, `vendor`, `date`, `total`.
- **`AuditFlag`**: `flag_type`, `severity` (`"HIGH"` or `"MEDIUM"`), `message`, `evidence` (dict of exact numbers).
- **`_coerce_decimal(value)`**: A `@field_validator(..., mode="before")` on `Line`, `Invoice`, `PO`, and `ContractRate`. If the LLM returns `"1,95,000.00"` (with commas) or a `float`, it strips commas/spaces or converts via `str()` so `Decimal` never inherits binary float inaccuracy.

### `src/checks.py` — Deterministic Audit Rules
- **`_normalize(text)`**: Lowercases, strips, and collapses extra spaces (`" ".join(text.lower().strip().split())`) so minor spacing/casing differences don't break matching.
- **`check_duplicate_invoice(invoice, invoice_history)`**:
  - Loops through `invoice_history`. If both `_normalize(prev.invoice_no) == _normalize(invoice.invoice_no)` and `_normalize(prev.vendor) == _normalize(invoice.vendor)`, returns a `HIGH` severity `DUPLICATE_INVOICE` flag with `previous_date` and `previous_total`.
- **`check_total_over_po(invoice, po)`**:
  - If `po is None`, returns `None`.
  - If `invoice.total > po.max_amount`, calculates `excess = invoice.total - po.max_amount` and returns a `HIGH` severity `TOTAL_OVER_PO` flag.
- **`check_wrong_unit_price(invoice, po, contract_rates)`**:
  - Builds `rate_map`: maps normalized `item_description` -> `agreed_unit_price` for all `contract_rates` matching the invoice's vendor.
  - Also adds `po.lines` to `rate_map` using `.setdefault(...)` (meaning contract rate takes priority; PO rate is the fallback if no contract rate exists for that item).
  - For each `line` in `invoice.lines`, if `line.unit_price != expected_price`, calculates `diff = line.unit_price - expected_price` and appends a `HIGH` severity `WRONG_UNIT_PRICE` flag.
- **`check_missing_tax(invoice)`**:
  - If `invoice.tax_amount <= Decimal("0")`, returns a `MEDIUM` severity `MISSING_TAX` flag.
- **`run_all_checks(invoice, po, contract_rates, invoice_history)`**:
  - Runs all 4 functions in sequence and returns `list[AuditFlag]`.

### `src/generate_data.py` — Synthetic Data, SQLite & PDFs
- **`init_db(db_path)`**: Creates 4 tables in `data/audit.db`:
  1. `purchase_orders` (`po_number`, `vendor`, `max_amount`, `currency`, `lines_json`)
  2. `contract_rates` (`id`, `vendor`, `item_description`, `agreed_unit_price`, `unit`)
  3. `invoice_history` (`id`, `invoice_no`, `vendor`, `invoice_date`, `total`)
  4. `audit_results` (`id`, `invoice_no`, `vendor`, `po_number`, `pdf_path`, `status`, `flags_json`, `audit_note`, `review_decision`, `reviewer_comment`, `extracted_json`, `tool_calls`, `created_at`)
  - Clears `purchase_orders`, `contract_rates`, and `invoice_history` before re-seeding so re-running is idempotent.
- **PO & Invoice Calculations**:
  - Seeds 4 vendors (`Bharat Freight Logistics`, `Deccan Cold Storage Pvt Ltd`, `Kaveri Customs & Clearing`, `Sahyadri Fleet Services`).
  - Creates `PO-4471` (`10 trips @ 18,500`, `max_amount = 185000.00`) plus 14 more POs (`PO-4501`..`PO-4514`) where `max_amount = (qty * rate * 1.18).quantize(Decimal("0.01"))` (includes 18% GST headroom).
  - Generates 40 invoices (`INV-2026-001`..`INV-2026-040`):
    - `1` `spec_4471` (`INV-2026-001`: 10 trips @ `19500.00`, 0% tax -> plants `WRONG_UNIT_PRICE`, `TOTAL_OVER_PO`, `MISSING_TAX`).
    - `18` `clean` (exact PO qty/rate, 18% GST).
    - `5` `duplicate` (inserts a prior record into `invoice_history` 10 days earlier).
    - `6` `over_po` (adds `+3` to PO quantity so total exceeds `max_amount`).
    - `5` `wrong_price` (reduces qty by 2 so total stays under PO limit, adds `+1000.00` to `unit_price`; if 18% GST still pushes total over `max_amount`, also records `TOTAL_OVER_PO` in `answers.json`).
    - `5` `missing_tax` (`tax_rate = 0.00`).
  - Line & total math: `line_total = (qty * unit_price).quantize(Decimal("0.01"))`, `tax_amount = (line_total * tax_rate).quantize(Decimal("0.01"))`, `total = (line_total + tax_amount).quantize(Decimal("0.01"))`.
- **3 Varied PDF Layouts**:
  - `_draw_invoice_layout_a`: Dark-blue top banner with tabular columns.
  - `_draw_invoice_layout_b`: Boxed two-column metadata header with `Rs.` prefix.
  - `_draw_invoice_layout_c`: Green left accent bar with numbered inline item strings.
  - Rotates layouts via `LAYOUT_RENDERERS[(idx - 1) % 3]`.
- **`data/answers.json`**: Maps each PDF filename (e.g. `"INV-2026-001.pdf"`) to its `planted_flags`, `scenario`, `po_number`, `vendor`, and `is_clean`.

### `src/extract.py` — PDF Reading & LLM Structured Extraction
- **`get_llm(temperature=0.0)`**:
  - `LLM_PROVIDER=ollama` (default): `ChatOpenAI(base_url="http://localhost:11434/v1", api_key="ollama", model="qwen2.5:1.5b")`.
  - `LLM_PROVIDER=openai`: `ChatOpenAI(model=OPENAI_MODEL)`.
  - `LLM_PROVIDER=azure`: `AzureChatOpenAI(...)`.
- **`read_pdf_text(pdf_path)`**:
  - Checks `PDF_EXTRACTOR` (`auto` | `pdfplumber` | `azure_doc_intel`).
  - If `azure_doc_intel` (or `auto` with `AZURE_DOC_INTEL_ENDPOINT` + `AZURE_DOC_INTEL_KEY` set), calls `read_pdf_with_azure_doc_intel()` using `DocumentIntelligenceClient` with `model_id="prebuilt-layout"`.
  - Otherwise calls `read_pdf_with_pdfplumber()`.
- **`_strip_code_fences(raw)`**: Uses regex to unwrap ````json ... ```` if the local model adds markdown fences.
- **`extract_invoice_from_pdf(pdf_path, max_retries=1)`**:
  - For `ollama`: binds `response_format={"type": "json_object"}` and validates with `Invoice.model_validate_json(cleaned)`.
  - For `openai`/`azure`: uses `llm.with_structured_output(Invoice)`.
  - On `ValidationError` / `JSONDecodeError` / `Exception`, retries once appending the error message; if still failing, returns `ExtractionResult(invoice=None, failed=True, ...)`.

### `src/tools.py` — SQLite Layer & LangChain Tools
- **Helpers**: `fetch_po(po_number)`, `fetch_contract_rates(vendor)`, `fetch_invoice_history(vendor)`, `save_audit_result(record)`, `list_audit_results(status_filter)`, `update_review_decision(audit_id, decision, comment)`.
- **LangChain `@tool`s**: `lookup_po`, `lookup_contract_rate`, `check_duplicate` — wrap the helpers above so LangGraph/LangSmith can trace tool calls and count them.

### `src/graph.py` — LangGraph Workflow
- **`AuditState`**: `TypedDict` holding `pdf_path`, `invoice`, `extraction_failed`, `extraction_attempts`, `extraction_error`, `po`, `contract_rates`, `invoice_history`, `tool_calls`, `flags`, `audit_note`, `status`, `review_decision`, `audit_id`.
- **Nodes**: `extract_node` -> (`_route_after_extract`) -> `match_po_node` -> `run_checks_node` -> `draft_note_node` -> `review_if_flagged_node` -> `save_node` -> `END`.
- **`audit_invoice(pdf_path)`**: Compiles `build_audit_graph()` and invokes it on a single PDF.

### `evals/evaluate.py` — Precision, Recall & Tool-Call Scorecard
- **`compute_metrics(predictions, ground_truth, flag_types)`**:
  - For each of the 4 `FlagType`s, counts:
    - **TP** (True Positive): predicted AND in `answers.json`
    - **FP** (False Positive): predicted AND NOT in `answers.json`
    - **FN** (False Negative): NOT predicted AND in `answers.json`
  - Calculates `precision = tp / (tp + fp)` (defaults to `1.0` if `tp + fp == 0`) and `recall = tp / (tp + fn)` (defaults to `1.0` if `tp + fn == 0`).
- **`run_evaluation(data_dir, limit=None)`**: Runs `audit_invoice()` across all PDFs in `answers.json`, tracks `extraction_failures` and `avg_tool_calls = total_tool_calls / len(doc_ids)`, and optionally syncs the dataset to LangSmith via `_log_to_langsmith()` if `LANGSMITH_API_KEY` is set.

### `src/gl_recon.py` — Part 2: GL vs Bank Reconciliation
- **`generate_gl_data(data_dir)`**: Writes `data/gl_ledger.csv` (6 rows) and `data/bank_extract.csv` (5 rows) with 5 planted breaks:
  - `TXN-1002`: Amount mismatch (`48000.00` vs `47500.00`)
  - `TXN-1003`: Timing difference (date `2026-11-03` vs `2026-11-04`, same amount `19000.00`)
  - `TXN-1004`: Duplicate in ledger (appears twice in `gl_ledger.csv`)
  - `TXN-1005`: Missing in bank (`left_only`)
  - `TXN-1006`: Missing in ledger (`right_only`)
- **`reconcile_gl(ledger_path, bank_path)`**:
  1. Uses `groupby("reference_key").size()` on both DataFrames to flag `DUPLICATE_LEDGER` and `DUPLICATE_BANK` where `count > 1`.
  2. Deduplicates by `reference_key` and runs `pd.merge(..., on="reference_key", how="outer", indicator=True)`.
  3. Checks `_merge`: `left_only` -> `MISSING_IN_BANK`, `right_only` -> `MISSING_IN_LEDGER`, `both` -> compares `Decimal(amount_ledger) != Decimal(amount_bank)` for `AMOUNT_MISMATCH` (`diff = amt_l - amt_b`), else compares `posting_date_ledger != posting_date_bank` for `TIMING_DIFFERENCE`.
- **`propose_break_causes(recon_result)`**: Sends the code-generated break list to the LLM to propose a 1-sentence `likely_cause` per `reference_key` (with a deterministic fallback dictionary if the LLM is unavailable).

### `src/api.py` & `ui/app.py` — REST API & Human Review Console
- **`src/api.py` (FastAPI)**:
  - `GET /health` -> `{"status": "ok"}`
  - `POST /audit/upload` -> validates `.pdf` extension, saves to `data/uploads/`, runs `audit_invoice()`, returns status, flags, note, and extracted JSON.
  - `GET /audits?status=FLAGGED` -> returns `list_audit_results(status_filter)`.
  - `POST /audits/{audit_id}/review` -> validates `APPROVE` or `REJECT`, updates SQLite via `update_review_decision()`.
  - `POST /gl-recon/run` -> generates GL CSVs if missing and returns `reconcile_gl()`.
- **`ui/app.py` (Streamlit)**:
  - **Tab 1 (Invoice Audit Review)**: Sidebar status filter (`FLAGGED`, `EXTRACTION_FAILED`, `APPROVED`, `ALL`), invoice selector dropdown, left column showing embedded base64 PDF + raw text expander, right column showing status/tool calls/flags/AI note/extracted JSON + optional comment + **Approve** / **Reject** buttons.
  - **Tab 2 (GL Reconciliation)**: Button to generate & reconcile synthetic GL data, displaying summary JSON and interactive breaks table with proposed causes.

### Tests, Packaging, CI & Free-Tier Terraform
- **`tests/test_checks.py`** (6 tests): Tests `PO-4471` (triggers 3 flags), clean invoice (0 flags), and each of the 4 rules individually.
- **`tests/test_gl_and_eval.py`** (2 tests): Tests all 5 GL break types and precision/recall math.
- **`pyproject.toml`**: Sets `pythonpath = ["."]` so `pytest` finds `src` and `evals` automatically.
- **`Dockerfile` & `docker-compose.yml`**: Packages FastAPI (`:8000`) and Streamlit (`:8501`) sharing `./data`.
- **`.github/workflows/ci.yml`**: Runs `pytest -v` and `python -m src.generate_data` on every push/PR to `main`.
- **`infra/main.tf`**: Provisions **only free-tier Azure resources**:
  - `azurerm_cognitive_account` (`FormRecognizer`, `sku_name = "F0"`, 500 pages/month free)
  - `azurerm_log_analytics_workspace` (`daily_quota_gb = 0.1`, within 5 GB/month free grant)
  - `azurerm_container_app` (Consumption plan, `min_replicas = 0`, `0.25 vCPU`, `0.5 GiB`, within Azure Container Apps monthly free grant).
