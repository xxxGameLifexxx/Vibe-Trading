"""Research mode takes the latest filing and gives aliases the same tie priority."""

import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from backtest.loaders import base, sec_edgar_client
from src.data_gateway import get_gateway
from src.data_gateway.reads import read
from src.tools.get_fundamentals_tool import GetFundamentalsTool
from tests.test_fundamentals_sec_units import _enable_loader_cache, _fact, _facts

_CIK = "0000002488"
_SYMBOL = "AMD.US"
_ORIGINAL = "2019-02-08"
_COMPARATIVE = "2020-02-04"
_AGGREGATE = 1250000000
_NONCURRENT = 1114000000
_CURRENT = 136000000


def _amd_facts(variant):
    path = Path(__file__).with_name("fixtures") / "amd_fy2018_debt_aliases.json"
    facts = json.loads(path.read_text(encoding="utf-8"))
    for tag, concept in facts["facts"]["us-gaap"].items():
        if variant == "original":
            keep = _ORIGINAL
        elif variant == "different-days":
            keep = {
                "LongTermDebt": _ORIGINAL,
                "LongTermDebtNoncurrent": _COMPARATIVE,
            }.get(tag)
        else:
            continue
        concept["units"]["USD"] = [
            row for row in concept["units"]["USD"] if row["filed"] == keep
        ]
    return facts


def _mock_sec(monkeypatch, facts):
    calls = []

    def fetch(cik):
        assert cik == _CIK
        calls.append(cik)
        return facts

    monkeypatch.setattr(sec_edgar_client, "get_company_facts", fetch)
    monkeypatch.setattr(
        sec_edgar_client, "cik_for", lambda ticker: _CIK if ticker == _SYMBOL else None
    )
    return calls


def _request(dates, *, field="total_debt", freq="annual", pit=True):
    return dict(
        symbols=[_SYMBOL],
        fields=[field],
        start=dates[0],
        end=dates[-1],
        freq=freq,
        source="sec",
        index=dates,
        pit=pit,
    )


def _execute(request):
    result = json.loads(GetFundamentalsTool().execute(**request))
    assert result["ok"] is True, result
    (field,) = request["fields"]
    return [row[_SYMBOL] for row in result["data"][field]]


@pytest.mark.parametrize(
    "variant,research",
    [
        ("original", [None, _AGGREGATE, _AGGREGATE]),
        ("both", [None, None, _AGGREGATE]),
        ("different-days", [None, None, _NONCURRENT]),
    ],
)
def test_amd_annual_debt_alias_priority_after_filing_selection(
    monkeypatch, variant, research
):
    _mock_sec(monkeypatch, _amd_facts(variant))
    dates = ["2019-02-07", _ORIGINAL, _COMPARATIVE]
    request = _request(dates)
    assert _execute(request) == [None, _AGGREGATE, _AGGREGATE]
    assert _execute(dict(request, pit=False)) == research


def test_same_span_flow_prefers_the_configured_alias_in_research(monkeypatch):
    filed = "2025-04-30"
    _mock_sec(
        monkeypatch,
        _facts(
            NetIncomeLoss={"USD": [_fact("2025-01-01", "2025-03-31", filed, 120)]},
            ProfitLoss={"USD": [_fact("2025-01-01", "2025-03-31", filed, 135)]},
        ),
    )
    request = _request(
        ["2025-04-29", filed, "2025-05-01"], field="net_income", freq="quarterly"
    )
    assert _execute(request) == [None, 120, 120]
    assert _execute(dict(request, pit=False)) == [None, 120, 120]


def test_research_uses_new_cache_keys_and_pit_can_reuse_its_raw_key(
    monkeypatch, tmp_path
):
    calls = _mock_sec(monkeypatch, _amd_facts("original"))
    _enable_loader_cache(monkeypatch, tmp_path)
    dates = [_ORIGINAL, "2019-02-09"]
    index = pd.DatetimeIndex(dates)
    digest = hashlib.sha256(index.asi8.tobytes()).hexdigest()
    for mode, value in [(True, _AGGREGATE), (False, _CURRENT)]:
        key = dict(
            source="sec_fundamentals",
            symbol=_SYMBOL,
            timeframe=f"annual:pit={int(mode)}:filed-date:{index.dtype}:{digest}",
            start_date=dates[0],
            end_date=dates[-1],
            fields=["total_debt"],
        )
        base.loader_cache_put(
            frame=pd.DataFrame({"total_debt": value}, index=index), **key
        )
        assert base.loader_cache_get(**key)["total_debt"].tolist() == [value, value]

    assert _execute(_request(dates)) == [_AGGREGATE, _AGGREGATE]
    assert calls == []

    research = _request(dates, pit=False)
    legacy = json.dumps(
        {
            "ok": True,
            "source": "sec",
            "freq": "annual",
            "pit": False,
            "symbols": [_SYMBOL],
            "fields": ["total_debt"],
            "data": {
                "total_debt": [
                    {"date": date.isoformat(), _SYMBOL: _CURRENT} for date in index
                ]
            },
        }
    )
    operation = f"tool:{GetFundamentalsTool.__module__}.{GetFundamentalsTool.__qualname__}:sec-flow-units-v1"
    assert (
        read(get_gateway(), operation, {"kwargs": research}, lambda: legacy) == legacy
    )

    assert _execute(research) == [_AGGREGATE, _AGGREGATE]
    assert calls == [_CIK]
    monkeypatch.setattr(
        sec_edgar_client, "cik_for", lambda *_: pytest.fail("gateway snapshot missed")
    )
    assert _execute(research) == [_AGGREGATE, _AGGREGATE]
