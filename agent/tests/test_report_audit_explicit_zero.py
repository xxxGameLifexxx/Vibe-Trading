"""Explicit financial zeroes stay eligible for report audit sampling."""

from __future__ import annotations

import json
from typing import Any

import pytest

from src.tools import financial_statements_tool
from src.tools.report_audit_tool import ReportAuditTool


def _audit(tool: ReportAuditTool, command: str, **kwargs: Any) -> dict[str, Any]:
    result = json.loads(tool.execute(command=command, **kwargs))
    assert result["status"] == "ok"
    return result


def test_audit_fails_when_an_explicit_zero_disagrees_with_a_filing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    filing = {
        "end": "2024-12-31",
        "filed": "2025-02-14",
        "accn": "0001234567-25-000001",
        "form": "10-K",
        "fy": 2024,
        "fp": "FY",
    }
    amounts = {"Assets": 100_000_000, "Liabilities": 10_000_000}
    concepts = {
        concept: {"units": {"USD": [{**filing, "val": value}]}}
        for concept, value in amounts.items()
    }
    monkeypatch.setattr(financial_statements_tool, "cik_for", lambda ticker: "1234567")
    monkeypatch.setattr(
        financial_statements_tool,
        "get_company_facts",
        lambda cik: {"facts": {"us-gaap": concepts}},
    )
    symbol = "AUDITFIXTURE.US"
    statement = json.loads(
        financial_statements_tool.FinancialStatementsTool().execute(
            code=symbol, statement="balance", period="annual"
        )
    )
    assert statement["ok"] and statement["source"] == "sec_edgar"
    facts = statement["data"][symbol]["periods"][0]
    assert facts["FILED"] == filing["filed"] and facts["ACCESSION"] == filing["accn"]
    assert facts["_units"] == {"Assets": "USD", "Liabilities": "USD"}

    tool = ReportAuditTool()
    extract = _audit(
        tool,
        "extract",
        ratio=1,
        seed=42,
        report_text=(
            "| USD millions | FY2024 |\n"
            "| --- | --- |\n"
            "| Assets | 100M |\n"
            "| Liabilities | 0M |\n"
        ),
    )
    results = [
        {
            **point,
            "fetched_value": facts[point["label"].split(" · ")[0]] / 1_000_000,
            "fetched_source": facts["ACCESSION"],
        }
        for point in extract["sample"]
    ]
    verdict = _audit(tool, "verdict", results=results)
    assert verdict["verdict"] == "FAIL"
    assert verdict["total"] == 2
    assert verdict["pass_count"] == 1
    failure = verdict["fail_items"][0]
    assert failure["label"] == "Liabilities · FY2024"
    assert failure["reported"] == 0 and failure["fetched"] == 10


def test_extract_keeps_prose_zero_and_skips_missing_cells() -> None:
    extract = _audit(
        ReportAuditTool(),
        "extract",
        ratio=1,
        seed=42,
        report_text=(
            "Payout ratio: 0% — confirmed\n\n"
            "| Metric | FY2024 |\n"
            "| --- | --- |\n"
            "| Liabilities | — |\n"
            "| Assets | |\n"
            "| Gross margin | 25% |\n"
        ),
    )
    assert [
        (p["label"], p["reported_value"], p["unit"]) for p in extract["sample"]
    ] == [
        ("Payout ratio", 0, "%"),
        ("Gross margin · FY2024", 25, "%"),
    ]


def _extract_and_verify_payout_report(
    report: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    tool = ReportAuditTool()
    extracted = _audit(tool, "extract", ratio=1, seed=42, report_text=report)
    actual = {"Payout ratio": 5, "Net income": -25}
    verdict = _audit(
        tool,
        "verdict",
        results=[
            {
                **point,
                "fetched_value": actual[point["label"].split(" · ")[0]],
                "fetched_source": "fixture",
            }
            for point in extracted["sample"]
        ],
    )
    return extracted, verdict


@pytest.mark.parametrize("payout_range", ["0–10%", "0-10%", "0% — 10%", "0 to 10%"])
@pytest.mark.parametrize("table", [False, True])
def test_range_endpoint_is_not_a_scalar_comparison(
    payout_range: str, table: bool
) -> None:
    report = (
        "| Metric | FY2024 |\n"
        "| --- | --- |\n"
        f"| Payout ratio | {payout_range} |\n"
        "| Net income | ($25M) |"
        if table
        else f"Payout ratio: {payout_range}\nNet income: ($25M)"
    )
    extracted, verdict = _extract_and_verify_payout_report(report)
    assert verdict["verdict"] == "PASS", verdict["fail_items"]
    assert verdict["total"] == 1
    assert [
        (point["label"].split(" · ")[0], point["reported_value"], point["unit"])
        for point in extracted["sample"]
    ] == [("Net income", -25, "M")]


def test_unavailable_cell_does_not_contribute_its_annotation() -> None:
    extracted, verdict = _extract_and_verify_payout_report(
        "| Metric | FY2024 |\n"
        "| --- | --- |\n"
        "| Payout ratio | N/A - 0 observations |\n"
        "| Net income | ($25M) |"
    )
    assert verdict["verdict"] == "PASS", verdict["fail_items"]
    assert verdict["total"] == 1
    assert [point["label"] for point in extracted["sample"]] == ["Net income · FY2024"]
