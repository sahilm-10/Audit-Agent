"""Tests for GL reconciliation and evaluation metric computation."""

from pathlib import Path

from evals.evaluate import compute_metrics
from src.gl_recon import generate_gl_data, reconcile_gl


def test_gl_reconciliation_finds_all_break_types(tmp_path: Path) -> None:
    ledger_path, bank_path = generate_gl_data(data_dir=tmp_path)
    result = reconcile_gl(ledger_path, bank_path)
    break_types = {b["break_type"] for b in result["breaks"]}

    assert break_types == {
        "DUPLICATE_LEDGER",
        "MISSING_IN_BANK",
        "MISSING_IN_LEDGER",
        "AMOUNT_MISMATCH",
        "TIMING_DIFFERENCE",
    }


def test_compute_metrics_precision_and_recall() -> None:
    gt = {
        "a.pdf": {"MISSING_TAX", "WRONG_UNIT_PRICE"},
        "b.pdf": {"DUPLICATE_INVOICE"},
    }
    preds = {
        "a.pdf": {"MISSING_TAX"},
        "b.pdf": {"DUPLICATE_INVOICE", "TOTAL_OVER_PO"},
    }
    metrics = compute_metrics(
        preds,
        gt,
        ["MISSING_TAX", "WRONG_UNIT_PRICE", "DUPLICATE_INVOICE", "TOTAL_OVER_PO"],
    )
    assert metrics["MISSING_TAX"]["precision"] == 1.0
    assert metrics["MISSING_TAX"]["recall"] == 1.0
    assert metrics["WRONG_UNIT_PRICE"]["recall"] == 0.0
    assert metrics["TOTAL_OVER_PO"]["precision"] == 0.0
