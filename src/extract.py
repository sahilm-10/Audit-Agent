"""PDF text extraction and LLM-based structured invoice parsing.

Supports:
- Local free LLM via Ollama (default: ``qwen2.5:1.5b`` at ``localhost:11434``),
  as well as OpenAI and Azure OpenAI.
- Local ``pdfplumber`` (free) or Azure AI Document Intelligence F0 Free Tier
  (500 pages/month free) when ``AZURE_DOC_INTEL_ENDPOINT`` and
  ``AZURE_DOC_INTEL_KEY`` are configured.

Validates LLM output with Pydantic ``Invoice``; retries once on failure before
routing the invoice to human review.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pdfplumber
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import AzureChatOpenAI, ChatOpenAI
from langsmith import traceable
from pydantic import ValidationError

from src.models import Invoice

load_dotenv()

EXTRACTION_SYSTEM_PROMPT = """You are a financial document extraction assistant.
Extract the invoice fields accurately from the raw PDF text and return ONLY valid JSON
matching this exact schema (no markdown, no explanation):
{
  "vendor": "exact vendor company name",
  "invoice_no": "invoice identifier e.g. INV-2026-001",
  "po_number": "purchase order reference e.g. PO-4471 or null",
  "date": "YYYY-MM-DD",
  "lines": [
    {
      "description": "line item description",
      "quantity": "numeric string",
      "unit_price": "numeric string",
      "line_total": "numeric string",
      "unit": "trip"
    }
  ],
  "tax_amount": "GST/tax numeric string (0.00 if missing or zero)",
  "total": "grand total numeric string"
}

Do NOT invent numbers or alter amounts. Extract exactly what appears on the invoice."""


@dataclass
class ExtractionResult:
    invoice: Optional[Invoice]
    raw_text: str
    attempts: int
    failed: bool
    error: Optional[str] = None


def get_llm(temperature: float = 0.0) -> ChatOpenAI | AzureChatOpenAI:
    """Create a chat model from environment variables (defaults to free local Ollama)."""
    provider = os.getenv("LLM_PROVIDER", "ollama").strip().lower()
    if provider == "azure":
        return AzureChatOpenAI(
            azure_deployment=os.environ["AZURE_OPENAI_DEPLOYMENT"],
            azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
            api_key=os.environ["AZURE_OPENAI_API_KEY"],
            api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-08-01-preview"),
            temperature=temperature,
        )
    if provider == "openai":
        api_key = os.getenv("OPENAI_API_KEY", "").strip()
        model_name = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip()
        base_url = os.getenv("OPENAI_BASE_URL", "").strip() or None
        # Auto-route Groq keys (gsk_...) or Groq model names to Groq's OpenAI-compatible endpoint
        if not base_url and (api_key.startswith("gsk_") or model_name.startswith(("llama-", "mixtral-", "gemma"))):
            base_url = "https://api.groq.com/openai/v1"
        return ChatOpenAI(
            model=model_name,
            api_key=api_key or None,
            base_url=base_url,
            temperature=temperature,
        )
    # Default: free local Ollama via OpenAI-compatible endpoint
    return ChatOpenAI(
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
        api_key="ollama",
        model=os.getenv("OLLAMA_MODEL", "qwen2.5:1.5b"),
        temperature=temperature,
    )


def read_pdf_with_pdfplumber(pdf_path: Path) -> str:
    """Extract plain text from all pages of a PDF using local pdfplumber."""
    pages: list[str] = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            text = page.extract_text() or ""
            if text.strip():
                pages.append(text)
    return "\n\n".join(pages)


def read_pdf_with_azure_doc_intel(pdf_path: Path) -> str:
    """Extract text & tables using Azure AI Document Intelligence (F0 Free Tier)."""
    from azure.ai.documentintelligence import DocumentIntelligenceClient
    from azure.core.credentials import AzureKeyCredential

    endpoint = os.environ["AZURE_DOC_INTEL_ENDPOINT"]
    key = os.environ["AZURE_DOC_INTEL_KEY"]
    client = DocumentIntelligenceClient(
        endpoint=endpoint,
        credential=AzureKeyCredential(key),
    )

    with pdf_path.open("rb") as f:
        poller = client.begin_analyze_document(
            model_id="prebuilt-layout",
            body=f,
        )
    result = poller.result()
    return result.content or ""


@traceable(name="read_pdf_text", run_type="tool")
def read_pdf_text(pdf_path: Path) -> str:
    """Extract PDF text via Azure Document Intelligence (if configured) or pdfplumber."""
    mode = os.getenv("PDF_EXTRACTOR", "auto").strip().lower()
    has_azure_di = bool(
        os.getenv("AZURE_DOC_INTEL_ENDPOINT") and os.getenv("AZURE_DOC_INTEL_KEY")
    )

    if mode == "azure_doc_intel" or (mode == "auto" and has_azure_di):
        return read_pdf_with_azure_doc_intel(pdf_path)
    return read_pdf_with_pdfplumber(pdf_path)


def _strip_code_fences(raw: str) -> str:
    text = raw.strip()
    match = re.search(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return text


@traceable(name="extract_invoice_from_pdf", run_type="chain")
def extract_invoice_from_pdf(
    pdf_path: Path,
    max_retries: int = 1,
) -> ExtractionResult:
    """Extract and Pydantic-validate an ``Invoice`` from a PDF.

    Retries once if LLM structured output or Pydantic validation fails.
    """
    raw_text = read_pdf_text(pdf_path)
    llm = get_llm(temperature=0.0)
    provider = os.getenv("LLM_PROVIDER", "ollama").strip().lower()

    last_error: Optional[str] = None
    attempts = 0

    for attempt in range(max_retries + 1):
        attempts = attempt + 1
        prompt = f"Extract the invoice fields as JSON from this document:\n\n{raw_text}"
        if last_error:
            prompt += (
                f"\n\nPrevious attempt failed validation with error: {last_error}. "
                "Return ONLY valid JSON matching the Invoice schema."
            )

        try:
            api_key = os.getenv("OPENAI_API_KEY", "").strip()
            is_custom_endpoint = bool(os.getenv("OPENAI_BASE_URL", "").strip()) or api_key.startswith("gsk_")
            use_native_structured = (
                provider == "azure"
                or (provider == "openai" and not is_custom_endpoint)
            )
            if use_native_structured:
                structured_llm = llm.with_structured_output(Invoice)
                extracted = structured_llm.invoke(
                    [
                        SystemMessage(content=EXTRACTION_SYSTEM_PROMPT),
                        HumanMessage(content=prompt),
                    ]
                )
                validated = (
                    Invoice.model_validate(extracted.model_dump())
                    if isinstance(extracted, Invoice)
                    else Invoice.model_validate(extracted)
                )
            else:
                # Local Ollama models work most reliably with explicit JSON mode + Pydantic validation
                json_llm = llm.bind(response_format={"type": "json_object"})
                response = json_llm.invoke(
                    [
                        SystemMessage(content=EXTRACTION_SYSTEM_PROMPT),
                        HumanMessage(content=prompt),
                    ]
                )
                cleaned = _strip_code_fences(str(response.content))
                validated = Invoice.model_validate_json(cleaned)

            return ExtractionResult(
                invoice=validated,
                raw_text=raw_text,
                attempts=attempts,
                failed=False,
            )
        except (ValidationError, json.JSONDecodeError, Exception) as exc:
            last_error = str(exc)

    return ExtractionResult(
        invoice=None,
        raw_text=raw_text,
        attempts=attempts,
        failed=True,
        error=last_error,
    )
