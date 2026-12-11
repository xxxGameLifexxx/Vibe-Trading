"""SEC flow arithmetic must use a single unit without hiding filing events."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from backtest.loaders import base, sec_edgar_client
from src.data_gateway import get_gateway
from src.data_gateway.reads import read
from src.tools.get_fundamentals_tool import GetFundamentalsTool

_SYMBOL = "MERC.US"
_CIK = "0001333274"
_FY_2013_FILING = "2014-02-21"
_NEXT_QUARTER_FILING = "2014-05-02"


def _mercer_facts():
    # Filing-backed subset from Mercer's 2012–14 consolidated XBRL reports.
    path = Path(__file__).with_name("fixtures") / "mercer_sec_unit_transition.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _fact(start, end, filed, value, form="10-Q"):
    return {"start": start, "end": end, "filed": filed, "val": value, "form": form}


def _facts(**concepts):
    return {
        "facts": {"us-gaap": {key: {"units": value} for key, value in concepts.items()}}
    }


def _mock_sec(monkeypatch, facts):
    calls = []

    def fetch(cik):
        assert cik == _CIK
        calls.append(cik)
        return facts

    monkeypatch.setattr(sec_edgar_client, "get_company_facts", fetch)
    monkeypatch.setattr(
        sec_edgar_client, "cik_for", lambda symbol: _CIK if symbol == _SYMBOL else None
    )
    return calls


def _request(freq, dates, *, fields=("revenue",), source="sec"):
    return dict(
        symbols=[_SYMBOL],
        fields=list(fields),
        start=dates[0],
        end=dates[-1],
        freq=freq,
        source=source,
        index=dates,
    )


def _execute(**request):
    payload = json.loads(GetFundamentalsTool().execute(**request))
    assert payload["ok"] is True, payload
    return payload


def _values(payload, field="revenue"):
    return [row[_SYMBOL] for row in payload["data"][field]]


@pytest.mark.parametrize("reverse_units", [False, True], ids=["eur-first", "usd-first"])
def test_mercer_flow_arithmetic_is_unavailable_after_the_currency_change(
    monkeypatch, reverse_units
):
    facts = _mercer_facts()
    if reverse_units:
        fact = facts["facts"]["us-gaap"]["Revenues"]
        fact["units"] = dict(reversed(list(fact["units"].items())))
    _mock_sec(monkeypatch, facts)

    annual = _execute(
        **_request("annual", ["2013-02-14", "2013-02-15", _FY_2013_FILING])
    )
    assert _values(annual) == [None, 834143000, 1088385000]
    assert set(annual) == {"ok", "source", "freq", "pit", "symbols", "fields", "data"}

    quarter = _execute(
        **_request("quarterly", ["2014-02-20", _FY_2013_FILING, "2014-02-22"])
    )
    ttm = _execute(
        **_request("ttm", [_FY_2013_FILING, "2014-05-01", _NEXT_QUARTER_FILING])
    )
    assert (_values(quarter), _values(ttm)) == (
        [203121000, None, None],
        [None, None, None],
    )


def test_actual_standalone_quarter_retains_precedence_over_synthesis(monkeypatch):
    facts = _mercer_facts()
    rows = facts["facts"]["us-gaap"]["Revenues"]["units"]["USD"]
    # Add a standalone quarter fixture, distinct from the consolidated subset.
    rows.append(
        _fact("2013-10-01", "2013-12-31", _FY_2013_FILING, 282682000, form="10-K")
    )
    _mock_sec(monkeypatch, facts)

    dates = ["2014-02-20", _FY_2013_FILING]
    assert _values(_execute(**_request("quarterly", dates))) == [203121000, 282682000]
    # The standalone Q4 USD fact is real. Its earlier EUR neighbors cannot sum with it.
    assert _values(_execute(**_request("ttm", dates))) == [None, None]


def test_mixed_standalone_quarters_end_a_previous_valid_ttm_until_recovery(monkeypatch):
    units = {"EUR": [], "USD": []}
    for pos, quarter in enumerate(pd.period_range("2012Q1", periods=8, freq="Q")):
        end = quarter.end_time.normalize()
        filed = (end + pd.Timedelta(days=35)).date().isoformat()
        units["EUR" if pos < 4 else "USD"].append(
            _fact(
                quarter.start_time.date().isoformat(),
                end.date().isoformat(),
                filed,
                (pos + 1) * 10,
                form="10-K" if quarter.quarter == 4 else "10-Q",
            )
        )
    _mock_sec(monkeypatch, _facts(Revenues=units))

    # The first USD filing is May 5. The sparse request skips that date.
    dates = ["2013-05-04", "2013-05-06", "2013-11-06", "2014-02-03", "2014-02-04"]
    assert _values(_execute(**_request("ttm", dates))) == [100, None, None, None, 260]


@pytest.mark.parametrize("unit", ["EUR", "USD"])
def test_same_unit_q4_and_ttm_keep_cadence_and_filing_visibility(monkeypatch, unit):
    rows = [
        _fact("2013-01-01", "2013-03-31", "2013-05-03", 10),
        _fact("2013-04-01", "2013-06-30", "2013-08-02", 20),
        _fact("2013-07-01", "2013-09-30", "2013-11-01", 30),
        _fact("2013-01-01", "2013-12-31", _FY_2013_FILING, 100, form="10-K"),
        _fact("2014-01-01", "2014-03-31", _NEXT_QUARTER_FILING, 50),
    ]
    _mock_sec(monkeypatch, _facts(Revenues={unit: rows}))

    dates = ["2014-02-20", _FY_2013_FILING, "2014-02-23", _NEXT_QUARTER_FILING]
    assert _values(_execute(**_request("quarterly", dates))) == [30, 40, 40, 50]
    assert _values(_execute(**_request("ttm", dates))) == [None, 100, 100, 140]


def test_latest_period_wins_when_two_quarters_share_a_filing_date(monkeypatch):
    publication = "2013-08-02"
    facts = _facts(
        Revenues={
            "USD": [
                _fact("2013-04-01", "2013-06-30", publication, 20),
                _fact("2013-01-01", "2013-03-31", publication, 10),
            ]
        }
    )
    _mock_sec(monkeypatch, facts)
    assert _values(_execute(**_request("quarterly", ["2013-08-01", publication]))) == [
        None,
        20,
    ]


def _enable_loader_cache(monkeypatch, tmp_path):
    monkeypatch.setattr(base, "loader_cache_enabled", lambda: True)
    monkeypatch.setattr(base, "loader_cache_root", lambda: tmp_path / "raw")


def test_gross_profit_fallback_cannot_replace_a_blocked_cell_on_warm_raw_cache(
    monkeypatch, tmp_path
):
    facts = _facts(
        GrossProfit={
            "EUR": [
                _fact("2013-01-01", "2013-03-31", "2013-05-03", 10),
                _fact("2013-04-01", "2013-06-30", "2013-08-02", 11),
                _fact("2013-07-01", "2013-09-30", "2013-11-01", 20),
            ],
            "USD": [
                _fact("2013-01-01", "2013-12-31", _FY_2013_FILING, 100, form="10-K")
            ],
        },
        Revenues={
            "EUR": [
                _fact("2012-10-01", "2012-12-31", "2013-02-15", 60, form="10-K"),
                _fact("2013-07-01", "2013-09-30", "2013-11-01", 90),
            ]
        },
        CostOfRevenue={
            "EUR": [
                _fact("2012-10-01", "2012-12-31", "2013-02-15", 20, form="10-K"),
                _fact("2013-07-01", "2013-09-30", "2013-11-01", 60),
            ]
        },
    )
    calls = _mock_sec(monkeypatch, facts)
    _enable_loader_cache(monkeypatch, tmp_path)
    dates = ["2013-02-15", "2014-02-20", _FY_2013_FILING, "2014-02-22"]
    request = _request("quarterly", dates, fields=("gross_profit", "revenue", "cogs"))
    cold = _execute(**request)
    # Different gateway request identity, with the same SEC raw cache key.
    warm = _execute(**dict(request, source="auto"))
    assert calls == [_CIK]
    assert warm["data"] == cold["data"]
    assert (_values(warm, "revenue")[-1], _values(warm, "cogs")[-1]) == (90, 60)
    assert _values(warm, "gross_profit") == [40, 20, None, None]


def test_legacy_sec_raw_and_gateway_caches_cannot_replay_mixed_values(
    monkeypatch, tmp_path
):
    calls = _mock_sec(monkeypatch, _mercer_facts())
    _enable_loader_cache(monkeypatch, tmp_path)
    request = _request("quarterly", [_FY_2013_FILING, "2014-02-22"])
    index = pd.DatetimeIndex(request["index"])
    digest = hashlib.sha256(index.asi8.tobytes()).hexdigest()
    legacy_key = dict(
        source="sec_fundamentals",
        symbol=_SYMBOL,
        timeframe=f"quarterly:pit=1:filed-date:{index.dtype}:{digest}",
        start_date=request["start"],
        end_date=request["end"],
        fields=["revenue"],
    )
    wrong = 476846000.0
    base.loader_cache_put(
        frame=pd.DataFrame({"revenue": wrong}, index=index), **legacy_key
    )
    assert base.loader_cache_get(**legacy_key)["revenue"].tolist() == [wrong, wrong]

    legacy_reply = json.dumps(
        {
            "ok": True,
            "source": "sec",
            "freq": "quarterly",
            "pit": True,
            "symbols": [_SYMBOL],
            "fields": ["revenue"],
            "data": {
                "revenue": [
                    {"date": date.isoformat(), _SYMBOL: wrong} for date in index
                ]
            },
        }
    )
    operation = (
        f"tool:{GetFundamentalsTool.__module__}.{GetFundamentalsTool.__qualname__}"
    )
    assert (
        read(get_gateway(), operation, {"kwargs": request}, lambda: legacy_reply)
        == legacy_reply
    )

    corrected = _execute(**request)
    assert _values(corrected) == [None, None]
    # Prove the new gateway snapshot serves the repeat before CIK lookup,
    # which would still run on a warm raw Parquet cache.
    monkeypatch.setattr(
        sec_edgar_client, "cik_for", lambda *_: pytest.fail("gateway snapshot missed")
    )
    assert _execute(**request) == corrected
    assert calls == [_CIK]
