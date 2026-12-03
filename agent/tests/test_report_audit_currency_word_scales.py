"""Audit the USD amount spellings used by the professional report guide."""

from __future__ import annotations

import json
from typing import Any

import pytest

from src.tools import financial_statements_tool as statements
from src.tools.report_audit_tool import ReportAuditTool


@pytest.fixture
def annual_facts(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    filing = {
        "start": "2024-01-01",
        "end": "2024-12-31",
        "filed": "2025-02-14",
        "accn": "0001234567-25-000001",
        "form": "10-K",
        "fy": 2024,
        "fp": "FY",
    }
    evidence = {
        concept: {"units": {"USD": [{**filing, "val": value}]}}
        for concept, value in {
            "Revenues": 96_221_000_000,
            "NetIncomeLoss": -25_000_000,
        }.items()
    }
    monkeypatch.setattr(statements, "cik_for", lambda ticker: "1234567")
    monkeypatch.setattr(
        statements, "get_company_facts", lambda cik: {"facts": {"us-gaap": evidence}}
    )
    symbol = "AUDITFIXTURE.US"
    result = json.loads(
        statements.FinancialStatementsTool().execute(
            code=symbol, statement="income", period="annual"
        )
    )
    assert result["ok"] and result["source"] == "sec_edgar"
    (facts,) = result["data"][symbol]["periods"]
    assert facts["REPORT_DATE"] == filing["end"]
    assert facts["PERIOD_START"] == filing["start"]
    assert facts["FILED"] == filing["filed"]
    assert facts["ACCESSION"] == filing["accn"]
    assert facts["_units"] == {"Revenues": "USD", "NetIncomeLoss": "USD"}
    assert facts["Revenues"] == 96_221_000_000
    assert facts["NetIncomeLoss"] == -25_000_000
    return facts


def _table(label: str, value: str) -> str:
    return f"| Metric | FY2024 |\n|---|---|\n| {label} | {value} |"


@pytest.mark.parametrize(
    ("report", "expected_verdict", "expected_points"),
    [
        pytest.param(
            _table("Revenue", "$96.22B"),
            "PASS",
            [("Revenue · FY2024", 96.22, "B", None)],
            id="compact_billion_table",
        ),
        pytest.param(
            _table("Revenue", "USD 96.22 billion"),
            "PASS",
            [("Revenue · FY2024", 96.22, "B", "USD")],
            id="documented_billion_table",
        ),
        pytest.param(
            _table("Net income", "USD −25 million"),
            "PASS",
            [("Net income · FY2024", -25, "M", "USD")],
            id="negative_million_table",
        ),
        pytest.param(
            "Revenue: USD 96.22 billion",
            "PASS",
            [("Revenue", 96.22, "B", "USD")],
            id="documented_billion_prose",
        ),
        pytest.param(
            "Revenue: USD 96.22 BILLION",
            "PASS",
            [("Revenue", 96.22, "B", "USD")],
            id="uppercase_billion_prose",
        ),
        pytest.param(
            "Net income: -USD 25 million",
            "PASS",
            [("Net income", -25, "M", "USD")],
            id="negative_million_prose",
        ),
        pytest.param(
            "Revenue: $96.22M\nNet income: ($25M)",
            "FAIL",
            [("Revenue", 96.22, "M", None), ("Net income", -25, "M", None)],
            id="wrong_compact_scale",
        ),
        pytest.param(
            "Revenue: USD 96.22 million\nNet income: ($25M)",
            "FAIL",
            [("Revenue", 96.22, "M", "USD"), ("Net income", -25, "M", None)],
            id="wrong_explicit_scale",
        ),
        pytest.param(
            "Revenue: USD 9.62 billion\nNet income: ($25M)",
            "FAIL",
            [("Revenue", 9.62, "B", "USD"), ("Net income", -25, "M", None)],
            id="wrong_explicit_billion_amount",
        ),
        pytest.param(
            _table("营收", "约USD 96.22 billion"),
            "PASS",
            [("营收 · FY2024", 96.22, "B", "USD")],
            id="approximate_chinese_table",
        ),
        pytest.param(
            _table("营收", "USD 96.22 billion同比增长"),
            "PASS",
            [("营收 · FY2024", 96.22, "B", "USD")],
            id="scale_before_chinese_table_text",
        ),
        pytest.param(
            "营收：USD 96.22 billion同比增长",
            "PASS",
            [("营收", 96.22, "B", "USD")],
            id="scale_before_chinese_prose",
        ),
        pytest.param(
            "营收：约USD 9.62 billion\n净利润：($25M)",
            "FAIL",
            [("营收", 9.62, "B", "USD"), ("净利润", -25, "M", None)],
            id="incorrect_approximate_chinese_prose",
        ),
        pytest.param(
            "营收：约$96.22B",
            "PASS",
            [("营收", 96.22, "B", None)],
            id="approximate_compact_chinese_prose",
        ),
    ],
)
def test_audit_uses_reported_currency_and_scale(
    annual_facts: dict[str, Any],
    report: str,
    expected_verdict: str,
    expected_points: list[tuple[str, float, str, str | None]],
) -> None:
    audit = ReportAuditTool()
    extract = json.loads(
        audit.execute(command="extract", report_text=report, ratio=1, seed=42)
    )
    assert extract["status"] == "ok"
    fact_by_label = {
        "Revenue": "Revenues",
        "Net income": "NetIncomeLoss",
        "营收": "Revenues",
        "净利润": "NetIncomeLoss",
    }
    scale_by_unit = {"": 1, "M": 1_000_000, "B": 1_000_000_000}
    results = []
    for point in extract["sample"]:
        concept = fact_by_label[point["label"].split(" · ")[0]]
        currency = point.get("currency")
        if currency is not None:
            assert currency == annual_facts["_units"][concept]
        results.append(
            {
                **point,
                "fetched_value": annual_facts[concept] / scale_by_unit[point["unit"]],
                "fetched_source": "SEC " + annual_facts["ACCESSION"],
            }
        )
    verdict = json.loads(audit.execute(command="verdict", results=results))
    assert verdict["status"] == "ok"
    assert verdict["verdict"] == expected_verdict
    assert verdict["total"] == len(expected_points)
    assert [
        (p["label"], p["reported_value"], p["unit"], p.get("currency"))
        for p in extract["sample"]
    ] == expected_points


def test_currency_word_scales_do_not_capture_unrelated_words() -> None:
    result = json.loads(
        ReportAuditTool().execute(
            command="extract",
            report_text=(
                "Owners: USD 96.22 billionaires\n"
                "Schedule: (2024) Million\n"
                "Gross margin: (25.3%)\n"
            ),
            ratio=1,
        )
    )
    (point,) = result["sample"]
    assert (point["label"], point["reported_value"], point["unit"]) == (
        "Gross margin",
        -25.3,
        "%",
    )
    assert "currency" not in point


@pytest.mark.parametrize(
    ("value", "expected_unit"),
    [
        ("XUSD 96.22 billion", ""),
        ("ÉUSD 96.22 billion", ""),
        ("USD 96.22 billionaires", ""),
        ("USD 96.22 billioné", ""),
        # The existing compact parser accepts the initial B in this table cell.
        pytest.param("USD 96.22 BİLLİON", "B", id="dotted_capital_i"),
        pytest.param("USD 96.22 bıllıon", "", id="dotless_lowercase_i"),
    ],
)
def test_table_words_inside_latin_tokens_do_not_set_explicit_currency(
    value: str, expected_unit: str
) -> None:
    result = json.loads(
        ReportAuditTool().execute(
            command="extract", report_text=_table("Revenue", value), ratio=1
        )
    )
    assert result["status"] == "ok", result
    (point,) = result["sample"]
    assert point["reported_value"] == 96.22
    assert point["unit"] == expected_unit
    assert "currency" not in point


@pytest.mark.parametrize("scale", ["BİLLİON", "bıllıon"])
def test_unsupported_scale_leaves_other_prose_claims_available(scale: str) -> None:
    report = f"Revenue: USD 96.22 {scale}\nNet income: ($25M)"
    result = json.loads(
        ReportAuditTool().execute(command="extract", report_text=report, ratio=1)
    )
    assert result["status"] == "ok", result
    (point,) = result["sample"]
    assert (point["label"], point["reported_value"], point["unit"]) == (
        "Net income",
        -25,
        "M",
    )
