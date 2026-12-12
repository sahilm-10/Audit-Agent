"""Day 3 (Part 2): Pandas-based GL vs Bank/Sub-ledger reconciliation.

Design rule: pandas outer merge + groupby counts + Decimal comparisons produce
the break list deterministically. The LLM only proposes likely causes from the
code-produced evidence.
"""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path
from typing import Any

import pandas as pd
from langchain_core.messages import HumanMessage, SystemMessage

from src.extract import get_llm


def generate_gl_data(data_dir: Path = Path("data")) -> tuple[Path, Path]:
    """Create synthetic GL ledger and bank extract CSVs with planted breaks."""
    data_dir.mkdir(parents=True, exist_ok=True)
    ledger_rows = [
        {"reference_key": "TXN-1001", "posting_date": "2026-11-01", "vendor": "Bharat Freight", "amount": "185000.00"},
        {"reference_key": "TXN-1002", "posting_date": "2026-11-02", "vendor": "Deccan Cold Storage", "amount": "48000.00"},
        {"reference_key": "TXN-1003", "posting_date": "2026-11-03", "vendor": "Kaveri Customs", "amount": "19000.00"},
        {"reference_key": "TXN-1004", "posting_date": "2026-11-04", "vendor": "Sahyadri Fleet", "amount": "72000.00"},
        # Duplicate on ledger side
        {"reference_key": "TXN-1004", "posting_date": "2026-11-04", "vendor": "Sahyadri Fleet", "amount": "72000.00"},
        # Missing from bank side (left_only)
        {"reference_key": "TXN-1005", "posting_date": "2026-11-05", "vendor": "Bharat Freight", "amount": "37000.00"},
    ]
    bank_rows = [
        {"reference_key": "TXN-1001", "posting_date": "2026-11-01", "vendor": "Bharat Freight", "amount": "185000.00"},
        # Amount difference (bank fee / short pay)
        {"reference_key": "TXN-1002", "posting_date": "2026-11-02", "vendor": "Deccan Cold Storage", "amount": "47500.00"},
        # Timing difference (posted a day later)
        {"reference_key": "TXN-1003", "posting_date": "2026-11-04", "vendor": "Kaveri Customs", "amount": "19000.00"},
        {"reference_key": "TXN-1004", "posting_date": "2026-11-04", "vendor": "Sahyadri Fleet", "amount": "72000.00"},
        # Missing from ledger side (right_only)
        {"reference_key": "TXN-1006", "posting_date": "2026-11-06", "vendor": "Unknown Bank Debit", "amount": "5500.00"},
    ]

    ledger_path = data_dir / "gl_ledger.csv"
    bank_path = data_dir / "bank_extract.csv"
    pd.DataFrame(ledger_rows).to_csv(ledger_path, index=False)
    pd.DataFrame(bank_rows).to_csv(bank_path, index=False)
    return ledger_path, bank_path


def reconcile_gl(ledger_path: Path, bank_path: Path) -> dict[str, Any]:
    """Find missing, duplicate, and amount-mismatch breaks deterministically."""
    ledger_df = pd.read_csv(ledger_path, dtype=str)
    bank_df = pd.read_csv(bank_path, dtype=str)

    breaks: list[dict[str, Any]] = []

    # 1. Detect duplicates via groupby counts
    ledger_counts = ledger_df.groupby("reference_key").size()
    for ref_key, count in ledger_counts.items():
        if count > 1:
            breaks.append(
                {
                    "reference_key": ref_key,
                    "break_type": "DUPLICATE_LEDGER",
                    "evidence": f"Appears {count} times in GL ledger.",
                }
            )

    bank_counts = bank_df.groupby("reference_key").size()
    for ref_key, count in bank_counts.items():
        if count > 1:
            breaks.append(
                {
                    "reference_key": ref_key,
                    "break_type": "DUPLICATE_BANK",
                    "evidence": f"Appears {count} times in bank extract.",
                }
            )

    # Deduplicate before outer merge for clean row-level comparison
    merged = pd.merge(
        ledger_df.drop_duplicates(subset=["reference_key"]),
        bank_df.drop_duplicates(subset=["reference_key"]),
        on="reference_key",
        how="outer",
        suffixes=("_ledger", "_bank"),
        indicator=True,
    )

    for _, row in merged.iterrows():
        ref = row["reference_key"]
        merge_status = row["_merge"]
        if merge_status == "left_only":
            breaks.append(
                {
                    "reference_key": ref,
                    "break_type": "MISSING_IN_BANK",
                    "evidence": (
                        f"Ledger amount INR {row['amount_ledger']} on "
                        f"{row['posting_date_ledger']} not found in bank extract."
                    ),
                }
            )
        elif merge_status == "right_only":
            breaks.append(
                {
                    "reference_key": ref,
                    "break_type": "MISSING_IN_LEDGER",
                    "evidence": (
                        f"Bank amount INR {row['amount_bank']} on "
                        f"{row['posting_date_bank']} not found in GL ledger."
                    ),
                }
            )
        else:
            amt_l = Decimal(str(row["amount_ledger"]))
            amt_b = Decimal(str(row["amount_bank"]))
            if amt_l != amt_b:
                diff = amt_l - amt_b
                breaks.append(
                    {
                        "reference_key": ref,
                        "break_type": "AMOUNT_MISMATCH",
                        "evidence": (
                            f"Ledger INR {amt_l:,.2f} vs Bank INR {amt_b:,.2f} "
                            f"(diff INR {diff:,.2f})."
                        ),
                    }
                )
            elif row["posting_date_ledger"] != row["posting_date_bank"]:
                breaks.append(
                    {
                        "reference_key": ref,
                        "break_type": "TIMING_DIFFERENCE",
                        "evidence": (
                            f"Matched amount INR {amt_l:,.2f}, but ledger date "
                            f"{row['posting_date_ledger']} != bank date {row['posting_date_bank']}."
                        ),
                    }
                )

    return {
        "summary": {
            "ledger_rows": len(ledger_df),
            "bank_rows": len(bank_df),
            "total_breaks": len(breaks),
        },
        "breaks": breaks,
    }


def propose_break_causes(recon_result: dict[str, Any]) -> dict[str, Any]:
    """Have the LLM propose a likely cause for each break using code evidence."""
    breaks = recon_result.get("breaks", [])
    if not breaks:
        return recon_result

    try:
        llm = get_llm(temperature=0.0)
        prompt = (
            "For each GL reconciliation break below, propose a brief 1-sentence "
            "likely accounting cause based strictly on the evidence. Return a JSON list "
            "of objects with keys 'reference_key' and 'likely_cause'.\n\n"
            f"{json.dumps(breaks, indent=2)}"
        )
        resp = llm.invoke(
            [
                SystemMessage(content="You are a financial controller assistant."),
                HumanMessage(content=prompt),
            ]
        )
        causes = json.loads(str(resp.content))
        cause_map = {c["reference_key"]: c["likely_cause"] for c in causes}
        for b in breaks:
            b["likely_cause"] = cause_map.get(b["reference_key"], "Needs manual investigation.")
    except Exception:
        fallback = {
            "DUPLICATE_LEDGER": "Possible double-posting in GL batch.",
            "DUPLICATE_BANK": "Possible duplicate bank settlement.",
            "MISSING_IN_BANK": "Unpresented payment or in-transit settlement.",
            "MISSING_IN_LEDGER": "Unrecorded bank fee, direct debit, or missing journal entry.",
            "AMOUNT_MISMATCH": "Possible bank charge, TDS deduction, or partial settlement.",
            "TIMING_DIFFERENCE": "Clearing/settlement timing lag between ledger and bank.",
        }
        for b in breaks:
            b["likely_cause"] = fallback.get(b["break_type"], "Needs manual investigation.")

    return recon_result
