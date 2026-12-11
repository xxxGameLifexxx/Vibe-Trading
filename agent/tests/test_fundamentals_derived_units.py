"""Exercise monetary unit compatibility through the public SEC loader and tool."""

from __future__ import annotations

import hashlib
import json

import pandas as pd
import pytest

from backtest.loaders import base, fundamentals_loader, sec_edgar_client
from src.data_gateway import get_gateway
from src.data_gateway.reads import read
from src.tools.get_fundamentals_tool import GetFundamentalsTool
from tests.test_fundamentals_sec_units import (
    _CIK,
    _FY_2013_FILING,
    _SYMBOL,
    _enable_loader_cache,
    _execute,
    _fact,
    _facts,
    _mercer_facts,
    _mock_sec,
    _request,
    _values,
)

_Q1 = ("2024-01-01", "2024-03-31", "2024-04-26")
_Q2 = ("2024-04-01", "2024-06-30", "2024-07-26")
_Q2_OTHER = (*_Q2[:2], "2024-07-29")
_ANNUAL_DATES = ["2014-02-20", _FY_2013_FILING, "2014-02-22"]


def test_mercer_annual_growth_is_unavailable_after_the_currency_change(monkeypatch):
    _mock_sec(monkeypatch, _mercer_facts())
    request = _request("annual", _ANNUAL_DATES, fields=("revenue", "revenue_growth"))
    response = _execute(**request)

    assert set(response) == {"ok", "source", "freq", "pit", "symbols", "fields", "data"}
    assert [row["date"][:10] for row in response["data"]["revenue"]] == _ANNUAL_DATES
    assert _values(response) == [834143000, 1088385000, 1088385000]
    assert _values(response, "revenue_growth") == [0.0, None, None]


def test_monetary_ratios_recover_when_all_reported_units_agree(monkeypatch):
    _mock_sec(
        monkeypatch,
        _facts(
            NetIncomeLoss={"EUR": [_fact(*_Q1, 20)], "USD": [_fact(*_Q2, 25)]},
            GrossProfit={"EUR": [_fact(*_Q1, 40)], "USD": [_fact(*_Q2, 50)]},
            LongTermDebt={"EUR": [_fact(*_Q1, 30)], "USD": [_fact(*_Q2, 36)]},
            StockholdersEquity={
                "EUR": [_fact(*_Q1, 50)],
                "USD": [_fact(*_Q2_OTHER, 60)],
            },
            Assets={"EUR": [_fact(*_Q1, 100)], "USD": [_fact(*_Q2_OTHER, 125)]},
            NetCashProvidedByUsedInOperatingActivities={
                "EUR": [_fact(*_Q1, 10)],
                "USD": [_fact(*_Q2_OTHER, 15)],
            },
            # Compatible fallback inputs cannot substitute for the reported gross profit.
            Revenues={"EUR": [_fact(*_Q1, 100)]},
            CostOfRevenue={"EUR": [_fact(*_Q1, 60)]},
        ),
    )
    expected = {
        "roe": (0.4, 25 / 60),
        "roa": (0.2, 0.2),
        "gross_profitability": (0.4, 0.4),
        "accruals": (0.1, 0.08),
        "leverage": (0.6, 0.6),
    }
    response = _execute(
        **_request(
            "quarterly",
            [_Q1[-1], _Q2[-1], _Q2_OTHER[-1]],
            fields=("gross_profit", *expected),
        )
    )

    assert _values(response, "gross_profit") == [40, 50, 50]
    for field, (first, last) in expected.items():
        values = _values(response, field)
        assert values == [pytest.approx(first), None, pytest.approx(last)], field


def test_gross_profit_fallback_propagates_its_selected_unit(monkeypatch):
    _mock_sec(
        monkeypatch,
        _facts(
            Revenues={"EUR": [_fact(*_Q1, 100)], "USD": [_fact(*_Q2, 100)]},
            CostOfRevenue={"EUR": [_fact(*_Q1, 60)], "USD": [_fact(*_Q2_OTHER, 60)]},
            Assets={"EUR": [_fact(*_Q1, 1000)], "USD": [_fact(*_Q2, 1000)]},
        ),
    )
    response = _execute(
        **_request(
            "quarterly",
            [_Q1[-1], _Q2[-1], _Q2_OTHER[-1]],
            fields=("gross_profit", "gross_profitability"),
        )
    )

    assert _values(response, "gross_profit") == [40, None, 40]
    assert _values(response, "gross_profitability") == [0.04, None, 0.04]


def test_growth_compares_units_on_the_same_local_365_day_lag(monkeypatch):
    def unit_rows(earlier, lagged, current):
        return {
            "EUR": [_fact("2022-01-01", "2022-12-31", "2023-02-15", earlier, "10-K")],
            "USD": [
                _fact("2023-01-01", "2023-12-31", "2024-03-10", lagged, "10-K"),
                _fact("2024-01-01", "2024-12-31", "2025-02-19", current, "10-K"),
            ],
        }

    _mock_sec(
        monkeypatch,
        _facts(
            Assets=unit_rows(100, 120, 150),
            Revenues=unit_rows(100, 120, 150),
            NetIncomeLoss=unit_rows(-100, -120, 150),
        ),
    )
    index = pd.DatetimeIndex(
        ["2025-03-10 00:00", "2025-03-09 00:00", "2025-03-10 14:00"],
        tz="America/New_York",
        name="price_time",
    )
    expected = {"asset_growth": 0.25, "revenue_growth": 0.25, "earnings_growth": 2.25}
    panels = fundamentals_loader.load_fundamental_panel(
        [_SYMBOL],
        list(expected),
        "2025-03-09",
        "2025-03-10",
        freq="annual",
        index=index,
    )

    for field, compatible in expected.items():
        expected_panel = pd.DataFrame(
            {_SYMBOL: [compatible, float("nan"), compatible]}, index=index
        )
        pd.testing.assert_frame_equal(panels[field], expected_panel)


def test_unusable_and_missing_units_do_not_match_across_cells(monkeypatch):
    other_symbol = "MSFT.US"
    facts = {
        _CIK: _facts(
            NetIncomeLoss={"shares": [_fact(*_Q1, 20)], "XXX": [_fact(*_Q2, 20)]},
            Assets={"shares": [_fact(*_Q1, 100)], "XXX": [_fact(*_Q2, 100)]},
        ),
        "0000789019": _facts(
            NetIncomeLoss={"USD": [_fact(*_Q1, 10)]},
            Assets={"USD": [_fact(*_Q1, 100)]},
            StockholdersEquity={"USD": [_fact(*_Q1, 50)]},
        ),
    }
    tickers = {_SYMBOL: _CIK, other_symbol: "0000789019"}
    monkeypatch.setattr(sec_edgar_client, "cik_for", tickers.get)
    monkeypatch.setattr(sec_edgar_client, "get_company_facts", facts.__getitem__)
    request = _request(
        "quarterly", [_Q1[-1], _Q2[-1]], fields=("net_income", "roa", "roe")
    )
    response = _execute(**dict(request, symbols=list(tickers)))

    assert _values(response, "net_income") == [20, 20]
    assert _values(response, "roa") == [None, None]
    assert _values(response, "roe") == [None, None]
    assert [row[other_symbol] for row in response["data"]["roa"]] == [0.1, 0.1]
    assert [row[other_symbol] for row in response["data"]["roe"]] == [0.2, 0.2]


def test_derived_unit_cache_version_and_parquet_round_trip(monkeypatch, tmp_path):
    calls = _mock_sec(monkeypatch, _mercer_facts())
    _enable_loader_cache(monkeypatch, tmp_path)
    request = _request("annual", _ANNUAL_DATES, fields=("revenue_growth",))
    dates = pd.DatetimeIndex(_ANNUAL_DATES)
    calculation_index = dates.union(dates - pd.Timedelta(days=365))
    digest = hashlib.sha256(calculation_index.asi8.tobytes()).hexdigest()
    old_raw_key = dict(
        source="sec_fundamentals",
        symbol=_SYMBOL,
        timeframe=f"annual:pit=1:filed-date:{calculation_index.dtype}:{digest}",
        start_date=request["start"],
        end_date=request["end"],
        fields=["revenue"],
    )
    old_values = pd.Series(834143000.0, index=calculation_index)
    old_values.loc[_FY_2013_FILING:] = 1088385000.0
    base.loader_cache_put(frame=old_values.to_frame("revenue"), **old_raw_key)
    assert base.loader_cache_get(**old_raw_key)["revenue"].equals(old_values)

    mixed_growth = 1088385000 / 834143000 - 1
    previous = json.dumps(
        {
            "ok": True,
            "source": "sec",
            "freq": "annual",
            "pit": True,
            "symbols": [_SYMBOL],
            "fields": ["revenue_growth"],
            "data": {
                "revenue_growth": [
                    {"date": date.isoformat(), _SYMBOL: value}
                    for date, value in zip(dates, [0.0, mixed_growth, mixed_growth])
                ]
            },
        }
    )
    old_operation = (
        f"tool:{GetFundamentalsTool.__module__}.{GetFundamentalsTool.__qualname__}"
        ":sec-flow-units-v1-research-alias-v1-q4-pit-v1"
    )
    assert (
        read(get_gateway(), old_operation, {"kwargs": request}, lambda: previous)
        == previous
    )

    corrected = _execute(**request)
    assert _values(corrected, "revenue_growth") == [0.0, None, None]
    assert calls == [_CIK]
    monkeypatch.setattr(
        sec_edgar_client,
        "get_company_facts",
        lambda *_: pytest.fail("raw cache missed"),
    )
    warm_raw = _execute(**dict(request, source="auto"))
    assert warm_raw["data"] == corrected["data"]
    monkeypatch.setattr(
        sec_edgar_client, "cik_for", lambda *_: pytest.fail("gateway snapshot missed")
    )
    assert _execute(**request) == corrected
