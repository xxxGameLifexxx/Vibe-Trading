"""Exercise which Q4 was available through the public SEC fundamentals tool."""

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
from tests.test_fundamentals_sec_units import _enable_loader_cache, _fact, _facts

_SYMBOL = "AMD.US"
_CIK = "0000002488"
_FY_FILED = "2014-02-21"
_LATER_DIRECT = "2014-03-03"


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


def _request(freq, dates, *, pit=True):
    return dict(
        symbols=[_SYMBOL],
        fields=["revenue"],
        start=dates[0],
        end=dates[-1],
        freq=freq,
        source="sec",
        index=dates,
        pit=pit,
    )


def _execute(**request):
    result = json.loads(GetFundamentalsTool().execute(**request))
    assert result["ok"] is True, result
    return result


def _values(result):
    return [row[_SYMBOL] for row in result["data"]["revenue"]]


@pytest.mark.parametrize(
    "snapshot,count", [("before", 65), ("after", 76), ("without-late-fact", 75)]
)
def test_amd_later_accepted_q4_alias_does_not_rewrite_2017(
    monkeypatch, snapshot, count
):
    # Accepted 10-Q/10-K revenue aliases in the archived source through 2018-02-27.
    fixture = Path(__file__).with_name("fixtures") / "amd_revenue_q4_filings.json"
    facts = json.loads(fixture.read_text(encoding="utf-8"))
    units = facts["facts"]["us-gaap"]["SalesRevenueNet"]["units"]
    if snapshot == "before":
        units["USD"] = [row for row in units["USD"] if row["filed"] < "2018-02-27"]
    elif snapshot == "without-late-fact":
        units["USD"] = [
            row
            for row in units["USD"]
            if (row["accn"], row["start"], row["end"])
            != ("0000002488-18-000042", "2016-09-25", "2016-12-31")
        ]
    assert len(units["USD"]) == count
    _mock_sec(monkeypatch, facts)

    dates = ["2017-02-20", "2017-02-21", "2017-05-08", "2017-08-03", "2017-11-02"]
    quarter = _execute(**_request("quarterly", dates))
    ttm = _execute(**_request("ttm", dates))
    assert (_values(quarter), _values(ttm)) == (
        [1307000000, 1106000000, 984000000, 1222000000, 1643000000],
        [4124000000, 4272000000, 4424000000, 4619000000, 4955000000],
    )


def _synthetic_facts(direct_filed, *, q2_filed="2013-08-02", candidate="valid"):
    earlier_quarters = [
        _fact("2013-01-01", "2013-03-31", "2013-05-03", 10),
        _fact("2013-04-01", "2013-06-30", q2_filed, 20),
        _fact("2013-07-01", "2013-09-30", "2013-11-01", 30),
    ]
    later_rows = [
        _fact("2013-01-01", "2013-12-31", _FY_FILED, 100, form="10-K"),
        _fact("2013-10-01", "2013-12-31", direct_filed, 77, form="10-K"),
    ]
    if candidate == "mixed":
        return _facts(Revenues={"EUR": earlier_quarters, "USD": later_rows})
    if candidate == "missing":
        del earlier_quarters[1]
    if candidate == "nonfinite":
        earlier_quarters[0]["val"] = float("inf")
    return _facts(Revenues={"USD": earlier_quarters + later_rows})


def test_pit_keeps_an_earlier_estimate_when_a_later_direct_amount_differs(monkeypatch):
    _mock_sec(monkeypatch, _synthetic_facts(_LATER_DIRECT))
    # The sparse query omits the annual filing day.
    dates = ["2014-02-20", "2014-02-22", _LATER_DIRECT, "2014-03-04"]
    assert _values(_execute(**_request("quarterly", dates, pit=False))) == [
        30,
        30,
        77,
        77,
    ]
    assert _values(_execute(**_request("ttm", dates, pit=False))) == [
        None,
        None,
        137,
        137,
    ]
    quarter = _execute(**_request("quarterly", dates))
    ttm = _execute(**_request("ttm", dates))
    assert (_values(quarter), _values(ttm)) == ([30, 40, 40, 40], [None, 100, 100, 100])


@pytest.mark.parametrize(
    "direct_filed", ["2014-02-20", _FY_FILED], ids=["earlier", "same-day"]
)
def test_direct_quarter_wins_if_it_was_available_earlier_or_on_the_same_day(
    monkeypatch, direct_filed
):
    _mock_sec(monkeypatch, _synthetic_facts(direct_filed))
    dates = ["2014-02-19", direct_filed, "2014-02-22"]
    assert _values(_execute(**_request("quarterly", dates))) == [30, 77, 77]


def test_later_input_filing_can_make_the_direct_quarter_available_first(monkeypatch):
    _mock_sec(monkeypatch, _synthetic_facts("2014-02-25", q2_filed="2014-03-01"))
    dates = [_FY_FILED, "2014-02-25"]
    assert _values(_execute(**_request("quarterly", dates))) == [30, 77]


@pytest.mark.parametrize("candidate", ["mixed", "missing", "nonfinite"])
def test_an_ineligible_estimate_does_not_displace_a_direct_quarter(
    monkeypatch, candidate
):
    _mock_sec(monkeypatch, _synthetic_facts(_LATER_DIRECT, candidate=candidate))
    dates = [_FY_FILED, "2014-02-22", _LATER_DIRECT]
    assert _values(_execute(**_request("quarterly", dates))) == [30, 30, 77]
    assert _values(_execute(**_request("ttm", dates))) == [None, None, None]


def _write_raw_cache(request, *, cache_source, value):
    index = pd.DatetimeIndex(request["index"])
    digest = hashlib.sha256(index.asi8.tobytes()).hexdigest()
    freq, pit = request["freq"], int(request["pit"])
    key = dict(
        source=cache_source,
        symbol=_SYMBOL,
        timeframe=(
            f"{freq}:pit={pit}:filed-date:{index.dtype}:{digest}"
            + (":alias-priority-v1" if not pit else "")
        ),
        start_date=request["start"],
        end_date=request["end"],
        fields=["revenue"],
    )
    base.loader_cache_put(frame=pd.DataFrame({"revenue": value}, index=index), **key)
    assert base.loader_cache_get(**key)["revenue"].tolist() == [value] * len(index)
    return index


def test_stale_pit_raw_and_gateway_caches_do_not_replay_the_prior_quarter(
    monkeypatch, tmp_path
):
    calls = _mock_sec(monkeypatch, _synthetic_facts(_LATER_DIRECT))
    _enable_loader_cache(monkeypatch, tmp_path)
    request = _request("quarterly", [_FY_FILED, "2014-02-22"])
    index = _write_raw_cache(
        request, cache_source="sec_fundamentals_unit_guard_v1", value=30
    )
    old = json.dumps(
        {
            "ok": True,
            "source": "sec",
            "freq": "quarterly",
            "pit": True,
            "symbols": [_SYMBOL],
            "fields": ["revenue"],
            "data": {
                "revenue": [{"date": date.isoformat(), _SYMBOL: 30} for date in index]
            },
        }
    )
    old_operation = f"tool:{GetFundamentalsTool.__module__}.{GetFundamentalsTool.__qualname__}:sec-flow-units-v1-research-alias-v1"
    assert read(get_gateway(), old_operation, {"kwargs": request}, lambda: old) == old

    corrected = _execute(**request)
    assert _values(corrected) == [40, 40]
    monkeypatch.setattr(
        sec_edgar_client, "cik_for", lambda *_: pytest.fail("gateway snapshot missed")
    )
    assert _execute(**request) == corrected
    assert calls == [_CIK]


def test_research_and_annual_raw_cache_identities_are_reusable(monkeypatch, tmp_path):
    calls = _mock_sec(monkeypatch, _synthetic_facts(_LATER_DIRECT))
    _enable_loader_cache(monkeypatch, tmp_path)
    dates = [_LATER_DIRECT, "2014-03-04"]
    for freq, pit, source, value in [
        ("annual", True, "sec_fundamentals", 100),
        ("quarterly", False, "sec_fundamentals_unit_guard_v1", 77),
    ]:
        request = _request(freq, dates, pit=pit)
        _write_raw_cache(request, cache_source=source, value=value)
        assert _values(_execute(**request)) == [value, value]
    assert calls == []
