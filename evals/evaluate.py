"""Evaluation script comparing LangGraph audit flags against data/answers.json.

Reports precision and recall per flag type, extraction failure rate, and
average tool calls per invoice. Optionally logs a dataset to LangSmith when
LANGSMITH_API_KEY is configured.
"""

from __future__ import annotations

import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv

from src.graph import audit_invoice
from src.models import FlagType

load_dotenv()


def compute_metrics(
    predictions: dict[str, set[str]],
    ground_truth: dict[str, set[str]],
    flag_types: list[str],
) -> dict[str, dict[str, float | int]]:
    """Compute per-flag-type precision, recall, TP, FP, FN."""
    metrics: dict[str, dict[str, float | int]] = {}
    for flag in flag_types:
        tp = fp = fn = 0
        for doc_id, expected in ground_truth.items():
            pred = predictions.get(doc_id, set())
            if flag in pred and flag in expected:
                tp += 1
            elif flag in pred and flag not in expected:
                fp += 1
            elif flag not in pred and flag in expected:
                fn += 1

        precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
        metrics[flag] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
        }
    return metrics


def run_evaluation(
    data_dir: Path = Path("data"),
    limit: int | None = None,
) -> dict[str, Any]:
    """Run the audit pipeline across generated PDFs and score against answers.json."""
    answers_path = data_dir / "answers.json"
    pdf_dir = data_dir / "pdfs"
    answers = json.loads(answers_path.read_text(encoding="utf-8"))

    doc_ids = sorted(answers.keys())
    if limit is not None:
        doc_ids = doc_ids[:limit]

    predictions: dict[str, set[str]] = {}
    ground_truth: dict[str, set[str]] = {}
    total_tool_calls = 0
    extraction_failures = 0

    for doc_id in doc_ids:
        pdf_path = pdf_dir / doc_id
        state = audit_invoice(pdf_path)

        if state.get("extraction_failed"):
            extraction_failures += 1
        total_tool_calls += int(state.get("tool_calls", 0))

        predicted_flags = {f["flag_type"] for f in state.get("flags", [])}
        predictions[doc_id] = predicted_flags
        ground_truth[doc_id] = set(answers[doc_id]["planted_flags"])

    flag_types = [f.value for f in FlagType]
    per_flag = compute_metrics(predictions, ground_truth, flag_types)
    avg_tool_calls = round(total_tool_calls / len(doc_ids), 2) if doc_ids else 0.0

    report = {
        "invoices_evaluated": len(doc_ids),
        "extraction_failures": extraction_failures,
        "avg_tool_calls": avg_tool_calls,
        "per_flag_metrics": per_flag,
    }

    if os.getenv("LANGSMITH_API_KEY"):
        _log_to_langsmith(answers, predictions, report)

    return report


def _log_to_langsmith(
    answers: dict[str, Any],
    predictions: dict[str, set[str]],
    report: dict[str, Any],
) -> None:
    """Optionally upload evaluation dataset and results to LangSmith."""
    try:
        from langsmith import Client

        client = Client()
        dataset_name = "invoice-audit-eval-v1"
        if not client.has_dataset(dataset_name=dataset_name):
            ds = client.create_dataset(dataset_name=dataset_name)
            for doc_id, meta in answers.items():
                client.create_example(
                    inputs={"pdf_filename": doc_id, "po_number": meta["po_number"]},
                    outputs={"planted_flags": meta["planted_flags"]},
                    dataset_id=ds.id,
                )
        print(f"LangSmith dataset '{dataset_name}' synced. Summary: {report}")
    except Exception as exc:
        print(f"LangSmith logging skipped: {exc}")


if __name__ == "__main__":
    summary = run_evaluation()
    print(json.dumps(summary, indent=2))
