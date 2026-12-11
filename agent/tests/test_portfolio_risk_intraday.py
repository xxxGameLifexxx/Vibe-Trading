"""Intraday risk uses the interval, the serving source and the listing."""

from __future__ import annotations

import json
import math
from itertools import accumulate
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
import yaml

from backtest.loaders import base, local_loader, okx, yahoo_loader, yfinance_loader
from src.market_data import fetch_market_data
from src.tools.portfolio_risk_tool import PortfolioRiskXrayTool


def _prices():
    # Fifteen +0.1% and fifteen -0.1% close-to-close returns.
    return list(accumulate([100.0] + [1.001, 0.999] * 15, lambda p, gain: p * gain))


def _minute_dates():
    return pd.date_range(
        "2025-03-03 09:30", periods=31, freq="5min", tz="America/New_York"
    )


def _run_tool(fetch, *, symbols=("AAPL.US",), source="yfinance"):
    return json.loads(
        PortfolioRiskXrayTool(data_fetcher=fetch).execute(
            symbols=list(symbols),
            source=source,
            interval="5m",
            start_date="2025-03-03",
            end_date="2025-04-25",
        )
    )


def _assert_us_minute_risk(payload):
    assert payload["status"] == "ok", payload
    data = payload["data"]
    assert data["inputs"]["return_observations"] == 30
    annual_multiplier = math.sqrt(252 * 78)
    sample_std = 0.001 * math.sqrt(30 / 29)
    annual_vol = sample_std * annual_multiplier
    assert data["volatility"] == pytest.approx(
        {
            "daily_vol": sample_std,
            "annualized_vol": annual_vol,
            "downside_deviation_annualized": 0.001
            * math.sqrt(15 / 30)
            * annual_multiplier,
        }
    )
    assert data["risk_contributions"]["annualized_volatility"] == pytest.approx(
        annual_vol
    )
    (holding,) = data["risk_contributions"]["assets"]
    assert holding["risk_contribution"] == pytest.approx(annual_vol)
    assert holding["contribution_pct"] == pytest.approx(100)
    assert payload["meta"]["periods_per_year"] == 19656
    assert payload["meta"]["daily_vol_basis"] == "per_observation"


@pytest.mark.parametrize("source", ["yfinance", "auto"])
def test_public_tool_uses_real_yfinance_minute_bars(monkeypatch, source):
    dates = _minute_dates()
    prices = _prices()
    provider_bars = pd.DataFrame(
        {
            "Open": prices,
            "High": prices,
            "Low": prices,
            "Close": prices,
            "Volume": 1000,
        },
        index=dates,
    )
    attempts = []

    class EmptyYahoo:
        name = "yahoo"

        def fetch(self, codes, start_date, end_date, *, interval):
            attempts.append("yahoo")
            return {}

    def download(tickers, *, interval, **kwargs):
        assert tickers == ["AAPL"]
        assert interval == "5m"
        attempts.append("yfinance")
        return provider_bars.copy()

    monkeypatch.setattr(base, "loader_cache_enabled", lambda: False)
    monkeypatch.setattr(yfinance_loader.yf, "download", download)
    snapshots = []

    def fetch(**kwargs):
        loaders = {"yahoo": EmptyYahoo, "yfinance": yfinance_loader.DataLoader}
        snapshot = fetch_market_data(
            **kwargs,
            loader_resolver=loaders.__getitem__,
            fallback_chain_provider=lambda _: ["yahoo", "yfinance"],
        )
        snapshots.append(snapshot)
        return snapshot

    payload = _run_tool(fetch, source=source)
    assert attempts == (["yahoo", "yfinance"] if source == "auto" else ["yfinance"])
    _assert_us_minute_risk(payload)
    provenance = snapshots[0]["_provenance"]["AAPL.US"]
    assert provenance["source"] == "yfinance"
    assert provenance["fallback_used"] == (source == "auto")


@pytest.mark.parametrize(
    "symbols,dates,served_source",
    [
        (("BTC-USD",), "minute", "yfinance"),
        (("EURUSD=X",), "minute", "yfinance"),
        (("AAPL.US", "BTC-USD"), "minute", "yfinance"),
        (("AAPL.US",), "daily", "yfinance"),
        (("AAPL.US",), "naive", "yfinance"),
        (("AAPL.US",), "missing", "yfinance"),
        (("AAPL.US",), "minute", "longbridge"),
        (("AAPL.US",), "minute", None),
    ],
    ids=[
        "crypto",
        "fx",
        "mixed",
        "daily-spacing",
        "unknown-single-clock",
        "no-dates",
        "other-source",
        "no-provenance",
    ],
)
def test_unverified_minute_basis_keeps_per_bar_risk(symbols, dates, served_source):
    records = [{"close": price} for price in _prices()]
    if dates != "missing":
        index = (
            _minute_dates()
            if dates in {"minute", "naive"}
            else pd.bdate_range("2025-03-03", periods=31)
        )
        if dates == "naive":
            index = index.tz_localize(None)
        for record, label in zip(records, index):
            record["date"] = label.isoformat()

    def fetch(**kwargs):
        return {
            **dict.fromkeys(symbols, records),
            "_provenance": (
                {sym: {"source": served_source} for sym in symbols}
                if served_source
                else {}
            ),
        }

    payload = _run_tool(fetch, symbols=symbols)
    assert payload["status"] == "ok", payload
    data = payload["data"]
    assert data["volatility"]["daily_vol"] == pytest.approx(0.001 * math.sqrt(30 / 29))
    assert data["volatility"]["annualized_vol"] is None
    assert data["volatility"]["downside_deviation_annualized"] is None
    assert data["risk_contributions"]["annualized_volatility"] is None
    for holding in data["risk_contributions"]["assets"]:
        assert holding["risk_contribution"] is None
        assert holding["contribution_pct"] == pytest.approx(100 / len(symbols))
    assert data["drawdown"]["max_drawdown"] < 0
    assert data["tail_risk"]["var_95"] == pytest.approx(0.001)
    assert data["tail_risk"]["expected_shortfall_95"] == pytest.approx(0.001)
    if len(symbols) == 2:
        assert data["diversification"]["diversification_ratio"] == pytest.approx(1)
    assert payload["meta"]["periods_per_year"] is None
    assert any("Annualization unavailable" in warning for warning in data["warnings"])


def test_thin_position_does_not_decide_minute_annualization_basis():
    records = [
        {"date": label.isoformat(), "close": price}
        for label, price in zip(_minute_dates(), _prices())
    ]

    def fetch(**kwargs):
        # Cache hits can lack optional timezone and timestamp basis metadata.
        return {
            "AAPL.US": records,
            "BTC-USD": [
                {
                    "date": (
                        label.tz_localize(None) + pd.Timedelta(minutes=1)
                    ).isoformat(),
                    "close": price,
                }
                for label, price in zip(_minute_dates()[:5], _prices())
            ],
            "_provenance": {
                "AAPL.US": {"source": "yahoo"},
                "BTC-USD": {"source": "yfinance"},
            },
        }

    payload = _run_tool(fetch, symbols=("AAPL.US", "BTC-USD"))
    _assert_us_minute_risk(payload)
    assert payload["data"]["inputs"]["symbols"] == ["AAPL.US"]
    assert payload["data"]["skipped"][0]["symbol"] == "BTC-USD"


def _provider_bars(dates, prices):
    return pd.DataFrame(
        {
            "Open": prices,
            "High": prices,
            "Low": prices,
            "Close": prices,
            "Volume": 1000,
        },
        index=dates,
    )


def _session(day, bars, spacing):
    return pd.date_range(
        f"2025-03-{day:02d} 09:30",
        periods=bars,
        freq=f"{spacing}min",
        tz="America/New_York",
    )


def _fetch_yahoo_family(**kwargs):
    loaders = {"yahoo": yahoo_loader.DataLoader, "yfinance": yfinance_loader.DataLoader}
    return fetch_market_data(
        **kwargs,
        loader_resolver=loaders.__getitem__,
        fallback_chain_provider=lambda _: ["yahoo", "yfinance"],
    )


def test_annualization_uses_the_actual_overlapping_return_spans(monkeypatch):
    shared = _session(4, 13, 30)
    first = _session(3, 78, 5).append(shared)
    second = shared.append(_session(5, 78, 5))
    prices = 100 * np.cumprod([1.0] + [1.001, 0.999] * 45)
    provider_bars = pd.concat(
        {"AAPL": _provider_bars(first, prices), "MSFT": _provider_bars(second, prices)},
        axis=1,
    )
    monkeypatch.setattr(base, "loader_cache_enabled", lambda: False)
    monkeypatch.setattr(
        yfinance_loader.yf, "download", lambda *args, **kwargs: provider_bars
    )

    result = _run_tool(_fetch_yahoo_family, symbols=("AAPL.US", "MSFT.US"))

    assert result["status"] == "ok", result
    assert result["data"]["inputs"]["return_observations"] == 12
    assert result["data"]["volatility"]["daily_vol"] == pytest.approx(
        0.001 * math.sqrt(12 / 11)
    )
    assert result["data"]["volatility"]["annualized_vol"] is None
    assert result["meta"]["periods_per_year"] is None


def test_fallback_aligns_yahoo_and_yfinance_bars_by_instant(monkeypatch, tmp_path):
    dates = _session(3, 78, 5).append(_session(4, 78, 5))
    bar_returns = np.random.default_rng(5).choice([-0.001, 0.001], len(dates) - 1)
    prices = 100 * np.cumprod(np.r_[1.0, 1.0 + bar_returns])
    provider_bars = _provider_bars(dates, prices)
    yahoo_rows = [
        {
            "trade_date": int(stamp.timestamp()),
            "open": price,
            "high": price,
            "low": price,
            "close": price,
            "volume": 1000,
        }
        for stamp, price in zip(dates, prices)
    ]

    def chart(code, **kwargs):
        assert kwargs["interval"] == "5m"
        return (yahoo_rows if code == "AAPL.US" else []), "USD"

    downloads = []

    def download(tickers, *, interval, **kwargs):
        assert tickers == ["MSFT"]
        assert interval == "5m"
        downloads.append(tickers)
        return provider_bars

    monkeypatch.setattr(base, "loader_cache_enabled", lambda: True)
    monkeypatch.setattr(base, "loader_cache_root", lambda: tmp_path / "prices")
    monkeypatch.setattr(yahoo_loader.yahoo_client, "get_chart", chart)
    monkeypatch.setattr(yfinance_loader.yf, "download", download)

    result = _run_tool(
        _fetch_yahoo_family, symbols=("AAPL.US", "MSFT.US"), source="auto"
    )

    assert result["status"] == "ok", result
    data = result["data"]
    assert data["inputs"]["return_observations"] == 155
    assert pd.Timestamp(data["inputs"]["first_date"]) == dates[0].tz_convert("UTC")
    assert data["correlation"]["avg_pairwise_abs"] == pytest.approx(1)
    assert data["volatility"]["annualized_vol"] == pytest.approx(
        bar_returns.std(ddof=1) * math.sqrt(19656)
    )
    assert result["meta"]["periods_per_year"] == 19656
    cached = _run_tool(
        _fetch_yahoo_family, symbols=("AAPL.US", "MSFT.US"), source="auto"
    )
    assert downloads == [["MSFT"]]
    assert cached == result


def test_return_cadence_does_not_measure_gaps_between_eligible_endpoints():
    dates = _session(3, 60, 5)
    bar_returns = [0.001, -0.001] * 10
    prices = [price for ret in bar_returns for price in (100, 100 * (1 + ret), None)]
    records = [
        {"date": stamp.isoformat(), "close": price}
        for stamp, price in zip(dates, prices)
    ]

    def fetch(**kwargs):
        return {"AAPL.US": records, "_provenance": {"AAPL.US": {"source": "yahoo"}}}

    result = _run_tool(fetch)

    assert result["status"] == "ok", result
    assert result["data"]["inputs"]["return_observations"] == 20
    assert result["meta"]["periods_per_year"] == 19656
    assert result["data"]["volatility"]["annualized_vol"] == pytest.approx(
        0.001 * math.sqrt(20 / 19) * math.sqrt(19656)
    )


def test_local_intraday_series_share_the_loader_utc_clock(tmp_path, monkeypatch):
    offset_dates = _minute_dates()
    utc_dates = offset_dates.tz_convert("UTC").tz_localize(None)
    sources = []
    symbols = ("AAPL.US", "MSFT.US")
    for symbol, dates in zip(symbols, (offset_dates, utc_dates)):
        path = tmp_path / f"{symbol}.csv"
        bars = _provider_bars(dates, _prices()).rename(columns=str.lower)
        bars.index = dates.map(pd.Timestamp.isoformat).rename("date")
        bars.to_csv(path)
        sources.append({"symbol": symbol, "type": "csv", "path": str(path)})
    config = tmp_path / "local.yaml"
    config.write_text(yaml.safe_dump({"sources": sources}), encoding="utf-8")
    monkeypatch.setattr(local_loader, "_CONFIG_PATH", config)
    monkeypatch.setattr(base, "loader_cache_enabled", lambda: False)

    def fetch(**kwargs):
        return fetch_market_data(
            **kwargs, loader_resolver={"local": local_loader.DataLoader}.__getitem__
        )

    result = _run_tool(fetch, symbols=symbols, source="local")

    assert result["status"] == "ok", result
    data = result["data"]
    assert pd.Timestamp(data["inputs"]["first_date"]) == offset_dates[0].tz_convert(
        "UTC"
    )
    assert data["inputs"]["return_observations"] == 30
    assert data["correlation"]["max_pair"]["corr"] == pytest.approx(1)
    assert data["volatility"]["daily_vol"] == pytest.approx(0.001 * math.sqrt(30 / 29))


def test_intraday_basket_refuses_unknown_yfinance_wall_clock():
    dates = _minute_dates()
    utc = dates.tz_convert("UTC").tz_localize(None)
    wall_clock = dates.tz_localize(None)
    prices = _prices()

    def fetch(**kwargs):
        return {
            "AAPL.US": [
                {"date": stamp.isoformat(), "close": price}
                for stamp, price in zip(utc, prices)
            ],
            "MSFT.US": [
                {"date": stamp.isoformat(), "close": price}
                for stamp, price in zip(wall_clock, prices)
            ],
            # Legacy yfinance cache entries can lack the SDK timezone.
            "_provenance": {
                "AAPL.US": {"source": "yahoo"},
                "MSFT.US": {"source": "yfinance"},
            },
        }

    result = _run_tool(fetch, symbols=("AAPL.US", "MSFT.US"))

    assert result["status"] == "error"
    assert "timezone" in result["error"]
    assert "MSFT.US" in result["error"]


def test_okx_epoch_clock_keeps_joint_crypto_diagnostics(monkeypatch):
    dates = pd.date_range("2025-03-03", periods=31, freq="5min", tz="UTC")
    rows = [
        [str(int(stamp.timestamp() * 1000)), *([str(price)] * 4), "100", "0", "0", "1"]
        for stamp, price in zip(dates, _prices())
    ][::-1]
    session = Mock()
    session.get.return_value.status_code = 200
    session.get.return_value.json.return_value = {"code": "0", "data": rows}
    monkeypatch.setattr(okx, "_okx_session", lambda: session)
    monkeypatch.setattr(base, "loader_cache_enabled", lambda: False)

    def fetch(**kwargs):
        return fetch_market_data(
            **kwargs,
            loader_resolver={"okx": okx.DataLoader}.__getitem__,
            fallback_chain_provider=lambda _: ["okx"],
        )

    result = _run_tool(fetch, symbols=("BTC-USDT", "ETH-USDT"), source="auto")

    assert result["status"] == "ok", result
    data = result["data"]
    assert data["inputs"]["return_observations"] == 30
    assert data["correlation"]["avg_pairwise_abs"] == pytest.approx(1)
    assert data["volatility"]["daily_vol"] == pytest.approx(0.001 * math.sqrt(30 / 29))
    assert result["meta"]["periods_per_year"] is None


def _run_yahoo_dates(dates):
    records = [
        {"date": stamp.isoformat(), "close": price}
        for stamp, price in zip(dates, _prices())
    ]

    def fetch(**kwargs):
        return {"AAPL.US": records, "_provenance": {"AAPL.US": {"source": "yahoo"}}}

    return _run_tool(fetch)


def test_regular_weekend_transition_across_dst_keeps_minute_annualization():
    friday = _session(7, 78, 5)[-16:]
    monday = _session(10, 78, 5)[:15]
    _assert_us_minute_risk(_run_yahoo_dates(friday.append(monday)))


@pytest.mark.parametrize("gap", ["intraday", "partial-session-edge", "skipped-session"])
def test_unproved_price_gaps_are_not_annualized_as_five_minute_returns(gap):
    if gap == "intraday":
        # Thirty minutes are measured in the middle of the sample even though
        # the median duration is five minutes.
        dates = _session(3, 36, 5).delete(slice(15, 20))
    elif gap == "partial-session-edge":
        dates = _session(7, 78, 5)[-17:-1].append(_session(10, 78, 5)[:15])
    else:
        dates = _session(7, 78, 5)[-16:].append(_session(11, 78, 5)[:15])

    result = _run_yahoo_dates(dates)

    assert result["status"] == "ok", result
    assert result["data"]["inputs"]["return_observations"] == 30
    assert result["data"]["volatility"]["daily_vol"] == pytest.approx(
        0.001 * math.sqrt(30 / 29)
    )
    assert result["data"]["volatility"]["annualized_vol"] is None
    assert result["meta"]["periods_per_year"] is None
