"""Agent tool: portfolio risk x-ray (Portfolio Studio slice).

Wraps ``backtest.risk_xray.compute_risk_xray`` with data fetching through the
standard loader fallback chain (``src.market_data.fetch_market_data``), so the
agent can ask "how risky is this basket" without caring which source serves
the prices. The computation itself is pure and unit-tested directly; this
file only does argument handling, panel shaping, and the JSON envelope.
"""

from __future__ import annotations

import json
import logging
import math
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Mapping
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import pandas as pd

from backtest.metrics import _normalize_interval, calc_bars_per_year
from backtest.risk_xray import MIN_HISTORY_DAYS, PERIODS_PER_YEAR, compute_risk_xray
from src.agent.tools import BaseTool
from src.market_data import fetch_market_data

logger = logging.getLogger(__name__)

_DEFAULT_LOOKBACK_DAYS = 365
_MAX_SYMBOLS = 50

# Candidate record keys that may carry the bar's date/timestamp after
# ``DataFrame.reset_index().to_dict("records")`` — loaders name the index
# differently ("date", "datetime", "trade_date", ...).
_DATE_KEYS = ("date", "datetime", "trade_date", "time", "timestamp")


def _intraday_provenance(source: Mapping[str, Any]) -> Mapping[str, Any]:
    provider = source.get("source")
    if provider in {"yahoo", "okx", "ccxt", "binance"}:
        # These adapters keep bar-open epochs as naive UTC labels. Binance
        # uses CCXT's parser. Missing metadata does not change those clocks.
        return {"timezone": "UTC", "timestamp_basis": "bar_open", **source}
    if provider in {"local", "mt5", "nobitex", "wallex"}:
        # LocalLoader normalizes intraday labels to UTC. The other three
        # convert epoch seconds. This establishes the clock only.
        return {"timezone": "UTC", **source}
    return source


def _intraday_index(
    index: pd.Index, timezone_name: str | None
) -> pd.DatetimeIndex | None:
    if isinstance(index, pd.RangeIndex):
        return None
    labels = index.astype(str)
    has_offset = labels.str.contains(r"(?:Z|[+-]\d{2}:?\d{2})$")
    if has_offset.any() and not has_offset.all():
        return None
    times = pd.to_datetime(
        labels, format="ISO8601", errors="coerce", utc=bool(has_offset.all())
    )
    if times.tz is None and timezone_name:
        try:
            times = times.tz_localize(
                ZoneInfo(timezone_name), ambiguous="NaT", nonexistent="NaT"
            )
        except (ValueError, ZoneInfoNotFoundError):
            return None
    if times.hasnans or times.has_duplicates:
        return None
    return times if times.tz is None else times.tz_convert("UTC")


def _align_intraday_closes(
    prices: dict[str, pd.Series], provenance: Mapping[str, Any]
) -> None:
    retained = [
        symbol
        for symbol, series in prices.items()
        if series.count() >= MIN_HISTORY_DAYS
    ]
    timestamp_bases = set()
    for symbol in retained:
        info = _intraday_provenance(provenance.get(symbol, {}))
        if info.get("timestamp_basis"):
            timestamp_bases.add(info["timestamp_basis"])
        times = _intraday_index(prices[symbol].index, info.get("timezone"))
        if len(retained) > 1 and (times is None or times.tz is None):
            raise ValueError(
                f"cannot align intraday prices for {symbol}: timestamps require an offset or a known source timezone"
            )
        if times is not None:
            prices[symbol] = prices[symbol].set_axis(times).sort_index()
    if len(timestamp_bases) > 1:
        raise ValueError("cannot align intraday prices with different timestamp bases")


class PortfolioRiskXrayTool(BaseTool):
    """Compute concentration, volatility, drawdown, tail risk, and
    co-movement for a weighted basket of symbols."""

    name = "portfolio_risk_xray"
    description = (
        "Portfolio risk x-ray: given symbols (and optional weights), fetch "
        "recent closes through the data fallback chain and compute "
        "concentration (HHI/effective N), annualized volatility and signed per-asset volatility contributions, max drawdown "
        "and observed drawdown periods, historical VaR/expected shortfall, "
        "diversification ratio, and correlation/beta. Drawdown periods use a "
        "constant-weight return model and observed bar durations, not account NAV. "
        "Long-only baskets are normalized to sum to 1; "
        "baskets with short positions preserve their signed exposure scale."
    )
    parameters = {
        "type": "object",
        "properties": {
            "symbols": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Symbols in the basket, e.g. [\"AAPL\", \"MSFT\", \"SPY\"].",
            },
            "weights": {
                "type": "object",
                "additionalProperties": {"type": "number"},
                "description": "Optional symbol → weight map. Equal weights when omitted.",
            },
            "start_date": {
                "type": "string",
                "description": (
                    "YYYY-MM-DD. Defaults to one year before end_date; monthly "
                    "bars use enough calendar months to meet the minimum history."
                ),
            },
            "end_date": {
                "type": "string",
                "description": "YYYY-MM-DD. Defaults to today (UTC).",
            },
            "source": {
                "type": "string",
                "description": "Data source preference; 'auto' (default) walks the fallback chain.",
            },
            "interval": {
                "type": "string",
                "description": "Bar interval passed to the loaders; defaults to '1D'.",
            },
        },
        "required": ["symbols"],
    }

    def __init__(self, data_fetcher: Callable[..., dict[str, Any]] | None = None) -> None:
        # Injectable for tests; production uses the real fallback chain.
        self._fetch = data_fetcher or fetch_market_data

    def execute(self, **kwargs: Any) -> str:
        try:
            return self._run(**kwargs)
        except Exception as exc:  # noqa: BLE001 — tool must always return JSON
            logger.warning("portfolio_risk_xray failed: %s", exc)
            return json.dumps(
                {"status": "error", "error": str(exc)}, ensure_ascii=False, allow_nan=False
            )

    # ------------------------------------------------------------------
    def _run(self, **kwargs: Any) -> str:
        symbols = kwargs.get("symbols")
        if not isinstance(symbols, list) or not symbols or not all(
            isinstance(s, str) and s.strip() for s in symbols
        ):
            raise ValueError("symbols must be a non-empty list of strings")
        symbols = [s.strip() for s in symbols]
        if len(symbols) > _MAX_SYMBOLS:
            raise ValueError(f"too many symbols ({len(symbols)}); cap is {_MAX_SYMBOLS}")

        weights, excluded_zero_weight_symbols = self._parse_weights(
            kwargs.get("weights"), symbols
        )
        symbols = [symbol for symbol in symbols if symbol in weights]
        source = str(kwargs.get("source") or "auto")
        interval = str(kwargs.get("interval") or "1D").strip()
        token = _normalize_interval(interval)
        intraday = token not in {"1D", "1W", "1M"}
        start_date, end_date = self._parse_dates(
            kwargs.get("start_date"), kwargs.get("end_date"), interval
        )

        fetch_options = {"include_provenance": True} if intraday else {}
        raw = self._fetch(
            codes=symbols,
            start_date=start_date,
            end_date=end_date,
            source=source,
            interval=interval,
            # Volatility, VaR/ES and drawdown need consecutive bars; the
            # shared row cap would sample the series down on longer windows.
            max_rows=0,
            **fetch_options,
        )
        prices = self._close_series(raw, symbols)
        unresolved = raw.get("_unresolved") if isinstance(raw, Mapping) else None
        if intraday:
            _align_intraday_closes(prices, raw.get("_provenance") or {})

        # Calendar bars have the same annual count across markets; preserve
        # the existing daily convention for other intervals.
        periods_per_year = (
            calc_bars_per_year(token) if token in {"1W", "1M"} else PERIODS_PER_YEAR
        )
        report = compute_risk_xray(
            prices if intraday else pd.DataFrame(prices),
            weights,
            periods_per_year=periods_per_year,
        )
        envelope = {
            "status": "ok",
            "data": report,
            "meta": {
                "start_date": start_date,
                "end_date": end_date,
                "interval": interval,
                "source": source,
                "unresolved_symbols": list(unresolved or []),
                "excluded_zero_weight_symbols": excluded_zero_weight_symbols,
            },
        }
        return json.dumps(envelope, ensure_ascii=False, indent=2, allow_nan=False)

    # ------------------------------------------------------------------
    @staticmethod
    def _parse_weights(
        raw: Any, symbols: list[str]
    ) -> tuple[dict[str, float], list[str]]:
        if raw is None:
            return {sym: 1.0 / len(symbols) for sym in symbols}, []
        if not isinstance(raw, Mapping):
            raise ValueError("weights must be an object mapping symbol → number")
        unknown = [sym for sym in raw if sym not in symbols]
        if unknown:
            raise ValueError(f"weights name symbols not in the basket: {sorted(unknown)}")
        missing = [sym for sym in symbols if sym not in raw]
        if missing:
            raise ValueError(f"weights missing basket symbols: {sorted(missing)}")
        weights = {}
        excluded = []
        for symbol in symbols:
            try:
                weight = float(raw[symbol])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"weight for {symbol!r} is not a number") from exc
            if not math.isfinite(weight):
                raise ValueError(f"weight for {symbol!r} is not finite")
            if weight == 0:
                excluded.append(symbol)
            else:
                weights[symbol] = weight
        if not weights:
            raise ValueError("weights must include at least one nonzero position")
        return weights, excluded

    @staticmethod
    def _parse_dates(
        start_raw: Any, end_raw: Any, interval: str = "1D"
    ) -> tuple[str, str]:
        end = (
            datetime.strptime(end_raw, "%Y-%m-%d").date()
            if isinstance(end_raw, str) and end_raw
            else datetime.now(timezone.utc).date()
        )
        if isinstance(start_raw, str) and start_raw:
            start = datetime.strptime(start_raw, "%Y-%m-%d").date()
        elif interval == "1M":
            # Keep the same minimum sample gate for every interval. Include an
            # extra calendar month so a partial boundary month is not needed.
            start = (pd.Timestamp(end) - pd.DateOffset(months=MIN_HISTORY_DAYS + 1)).date()
        else:
            start = end - timedelta(days=_DEFAULT_LOOKBACK_DAYS)
        if start >= end:
            raise ValueError(f"start_date {start} must be before end_date {end}")
        return start.isoformat(), end.isoformat()

    @staticmethod
    def _close_series(raw: Mapping[str, Any], symbols: list[str]) -> dict[str, pd.Series]:
        """Extract each price series before aligning dates across holdings."""
        series: dict[str, pd.Series] = {}
        for sym in symbols:
            records = raw.get(sym)
            if not records:
                continue
            times: list[Any] = []
            prices: list[float] = []
            for record in records:
                if not isinstance(record, Mapping):
                    continue
                when = next((record[k] for k in _DATE_KEYS if k in record), None)
                try:
                    price = float(record.get("close"))
                except (TypeError, ValueError):
                    # Keep this bar in the timeline: removing it would turn a
                    # multi-bar move across the gap into a one-bar return.
                    price = float("nan")
                times.append(when)
                prices.append(price)
            if not prices:
                continue
            # Mixed typed/untyped timestamps can't be sorted together; when any
            # bar lacks a date, trust loader order (chronological) instead.
            if any(when is None for when in times):
                series[sym] = pd.Series(prices, name=sym)
            else:
                series[sym] = pd.Series(prices, index=times, name=sym).sort_index()
        if not series:
            raise ValueError("no close prices returned for any requested symbol")
        return series
