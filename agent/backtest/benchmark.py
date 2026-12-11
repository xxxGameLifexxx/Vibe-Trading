"""Benchmark ticker resolution and fetch for backtest comparison.

Provides a lightweight, zero-dependency way to fetch benchmark reference
data given a set of strategy codes and a data source.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Iterable, Optional

import numpy as np
import pandas as pd

from backtest.engines._market_hooks import matched_market, strip_local_prefix
from backtest.loaders.base import resample_bars, source_interval
from backtest.loaders.registry import is_no_network_fallback_source
from backtest.loaders.yfinance_loader import DataLoader as YfinanceLoader
from backtest.metrics import (
    _normalize_interval,
    bar_returns,
    buy_and_hold_return,
    entry_returns,
)


# -------------------------------------------------------------------
# Benchmark map: market type → default ticker
# -------------------------------------------------------------------

MARKET_BENCHMARKS: dict[str, Optional[str]] = {
    "us_equity":  "SPY",
    "hk_equity":  "2828.HK",    # Hang Seng China Enterprises Index ETF
    "ca_equity":  "XIC.TO",     # S&P/TSX Capped Composite ETF
    "br_equity":  "BOVA11.SA",  # iShares Ibovespa ETF
    "a_share":    "000300.SH",  # CSI 300 (China A-share core index)
    "uk_equity": "^FTSE",
    "india_equity": "^NSEI",
    "kr_equity": "^KS11",
    "ar_equity": "^MERV",
    "crypto":     "BTC-USDT",
    "futures":    None,         # no common reference across contracts and venues
    "forex":      None,         # no universal benchmark
}


@dataclass
class BenchmarkResult:
    ticker:     str
    ret_series: pd.Series       # per-bar returns, index = timestamps
    total_ret: Optional[float]  # close-based return over the loaded prices
    close:      pd.Series       # benchmark closes, index = timestamps
    open:       Optional[pd.Series] = None  # benchmark opens, same index
    provenance: dict[str, str] = field(default_factory=dict)

    def on_evaluation_clock(
        self,
        dates: pd.DatetimeIndex,
        strategy_frames: Iterable[pd.DataFrame],
        interval: str,
    ) -> Optional[BenchmarkResult]:
        """Express benchmark labels on the strategy's established bar-open clock.

        Only a shared strategy clock and identified benchmark clock establish
        same-instant alignment. Legacy comparisons retain their input labels.
        Return None when known local labels cannot identify distinct instants.
        """
        if _normalize_interval(interval) in {"1D", "1W", "1M"}:
            return self
        source_timezone = self.provenance.get("source_timezone")
        if self.provenance.get("timestamp_basis") != "bar_open" or not source_timezone:
            return self

        evaluation_zones = set()
        for frame in strategy_frames:
            if frame.attrs.get("timestamp_basis") != "bar_open":
                return self
            if frame.index.tz is not None:
                # A mixed aware calendar uses offset-free UTC labels in _align.
                zone = str(dates.tz) if dates.tz is not None else "UTC"
            else:
                zone = frame.attrs.get("timezone")
            if not isinstance(zone, str) or not zone:
                return self
            evaluation_zones.add(zone)
        if len(evaluation_zones) != 1:
            # A single label clock cannot describe a mixture of local clocks.
            return self

        evaluation_timezone = evaluation_zones.pop()
        try:
            instants = self.close.index
            if instants.tz is None:
                instants = instants.tz_localize(
                    source_timezone, ambiguous="NaT", nonexistent="NaT"
                )
            aligned = instants.tz_convert(dates.tz or evaluation_timezone)
        except (ValueError, KeyError):
            return None
        if dates.tz is None:
            aligned = aligned.tz_localize(None)
        if aligned.hasnans or not aligned.is_unique:
            return None
        return replace(
            self,
            close=self.close.set_axis(aligned),
            open=self.open.set_axis(aligned) if self.open is not None else None,
            ret_series=self.ret_series.set_axis(aligned),
            provenance={**self.provenance, "evaluation_timezone": evaluation_timezone},
        )

    def input_prices(self) -> pd.DataFrame:
        """Return the exact reference prices used to evaluate this benchmark."""
        prices = self.close.to_frame("close")
        if self.open is not None:
            prices.insert(0, "open", self.open.reindex(prices.index))
        return prices

    def total_return_over(self, dates: pd.DatetimeIndex) -> Optional[float]:
        """Return the buy-and-hold return restricted to ``dates``.

        ``total_ret`` spans everything that was fetched, which is the requested
        ``start_date``..``end_date``. When the run declares a warm-up boundary
        the evaluated window is shorter than that, and grading a strategy over
        the short window against a benchmark measured over the long one is the
        mismatched-window error the warm-up boundary exists to prevent (#1240).

        The position is bought at the open of the first benchmark bar inside
        the window, the price the engine fills the strategy at (see
        ``metrics.entry_returns``), or at that bar's close when it has no
        usable open. Computed as a price relative rather than the compounded
        product of ``ret_series``, which is the only form that stays honest
        once a price series contains a non-positive prior close (#872).

        Args:
            dates: The evaluated bar index.

        Returns:
            The buy-and-hold return over the overlap, or ``None`` when fewer
            than two benchmark closes fall inside it.
        """
        equity = self.normalized_equity_over(dates)
        return float(equity.iloc[-1]) - 1.0 if equity is not None else None

    def normalized_equity_over(self, dates: pd.DatetimeIndex) -> Optional[pd.Series]:
        """Mark one fixed benchmark position against its entry price.

        Keep cash before entry and carry the last close through missing bars.
        Compounding per-bar returns would lose moves after a negative close.
        """
        aligned = self.close.reindex(dates)
        observed = aligned.dropna()
        if len(observed) < 2:
            return None
        entry = self._entry_open(observed.index[0])
        if entry is None:
            entry = float(observed.iloc[0])
        if not (np.isfinite(entry) and entry > 0 and np.isfinite(observed.iloc[-1])):
            return None
        return aligned.ffill().fillna(entry) / entry

    def returns_over(self, dates: pd.DatetimeIndex) -> pd.Series:
        """Per-bar returns of the same position on the evaluated bar index.

        Args:
            dates: The evaluated bar index.

        Returns:
            Returns on ``dates`` whose compounded total equals
            :meth:`total_return_over` while prices are positive.
        """
        close = self.close.reindex(dates)
        opens = self.open.reindex(dates) if self.open is not None else None
        return entry_returns(close, opens, label=f"benchmark {self.ticker}")

    def _entry_open(self, timestamp: Any) -> Optional[float]:
        if self.open is None or timestamp not in self.open.index:
            return None
        value = float(self.open.loc[timestamp])
        return value if np.isfinite(value) and value > 0 else None


def resolve_benchmark(
    strategy_codes: list[str],
    source:       str,
    start_date:   str,
    end_date:     str,
    interval:     str = "1D",
    explicit:     Optional[str] = None,
    loader:       Optional[Any] = None,
    *,
    aggregate_four_hours_in_utc: bool = False,
) -> Optional[BenchmarkResult]:
    """Resolve the appropriate benchmark ticker and fetch its return series.

    Args:
        strategy_codes: Instruments being backtested (used for market inference).
        source:         Data source name (tushare / yfinance / okx / akshare / ccxt).
        start_date:     Backtest start date.
        end_date:       Backtest end date.
        interval:       Bar interval (1m / 5m / 15m / 30m / 1H / 4H / 1D / 1W / 1M).
        explicit:       Override ticker (e.g. "SPY" passed via config).
        loader:         Loader of the configured data source. When given, the
                        benchmark is fetched through it first, falling back to
                        yfinance if it yields no data, except sources whose
                        contract prohibits a fallback to a different source.
        aggregate_four_hours_in_utc: Use the strategy's verified Yahoo four-hour
                        grid for the automatic yfinance reference.

    Returns:
        BenchmarkResult with return series and total return, or None if no
        benchmark applies (forex, or fetch failure).
    """
    ticker = explicit or default_benchmark(strategy_codes, source)
    if ticker is None:
        return None

    source_bound = is_no_network_fallback_source(source)
    if source_bound and getattr(loader, "name", None) != source:
        # Do not let a swapped loader bypass the configured source's boundary:
        # local must stay offline, and source-specific quote currencies and
        # explicit provider choices must not silently change for a benchmark.
        loader = None

    try:
        prepared = None
        if (
            aggregate_four_hours_in_utc
            and source == "auto"
            and loader is None
            and _normalize_interval(interval) == "4H"
            and not source_bound
        ):
            prepared = _four_hour_reference_in_utc(ticker, start_date, end_date)
        if prepared is None:
            bench_df = _fetch_benchmark(
                ticker,
                start_date,
                end_date,
                interval,
                loader=loader,
                allow_fallback=not source_bound,
            )
            provenance = None
        else:
            bench_df, provenance = prepared
    except Exception:
        return None

    result = benchmark_from_prices(ticker, bench_df, provenance=provenance)
    # Keep the full-fetch admission rule. A frozen result was already admitted;
    # a shorter trial window should apply the window's own entry-price rules.
    return result if result is not None and result.total_ret is not None else None


def benchmark_from_prices(
    ticker: str,
    prices: pd.DataFrame,
    *,
    provenance: dict[str, str] | None = None,
) -> BenchmarkResult | None:
    """Build a benchmark from bars already at the requested interval."""
    if prices.empty or "close" not in prices.columns:
        return None
    close = prices["close"].dropna()
    if len(close) < 2:
        return None
    opens = prices["open"].reindex(close.index) if "open" in prices.columns else None
    if provenance is None:
        zone = getattr(prices.index, "tz", None)
        observed = {
            "source": prices.attrs.get("benchmark_source"),
            "source_timezone": (
                str(zone) if zone is not None else prices.attrs.get("timezone")
            ),
            "timestamp_basis": prices.attrs.get("timestamp_basis"),
        }
        provenance = {
            key: value
            for key, value in observed.items()
            if isinstance(value, str) and value
        }
    return BenchmarkResult(
        ticker=ticker,
        ret_series=bar_returns(close, label=f"benchmark {ticker}"),
        total_ret=buy_and_hold_return(close),
        close=close,
        open=opens,
        provenance=provenance,
    )


# -------------------------------------------------------------------
# Internal helpers
# -------------------------------------------------------------------


def _four_hour_reference_in_utc(
    ticker: str,
    start_date: str,
    end_date: str,
) -> tuple[pd.DataFrame, dict[str, str]] | None:
    """Prepare yfinance hourly opens and closes on Yahoo's UTC-midnight grid."""
    hourly = _fetch_benchmark(ticker, start_date, end_date, "1H")
    source = hourly.attrs.get("benchmark_source")
    timezone = hourly.attrs.get("timezone")
    if (
        hourly.empty
        or source != "yfinance"
        or hourly.attrs.get("timestamp_basis") != "bar_open"
        or not isinstance(timezone, str)
        or not timezone
        or not isinstance(hourly.index, pd.DatetimeIndex)
    ):
        return None

    instants = hourly.index
    try:
        if instants.tz is None:
            instants = instants.tz_localize(
                timezone, ambiguous="NaT", nonexistent="NaT"
            )
        utc = instants.tz_convert("UTC")
    except (ValueError, KeyError):
        return None
    if utc.hasnans or not utc.is_unique:
        return None

    prices = hourly.set_axis(utc).resample("4h").agg({"open": "first", "close": "last"})
    # Keep the aware index through on_evaluation_clock. That step can then
    # reuse the instants while recording the original provider zone separately.
    return prices.dropna(), {
        "source": source,
        "source_timezone": timezone,
        "timestamp_basis": "bar_open",
        "aggregation_input_interval": "1H",
    }


def default_benchmark(codes: list[str], source: str) -> str | None:
    """Select a default only when all evaluated instruments identify one market."""
    market = _infer_market(codes, source)
    return MARKET_BENCHMARKS.get(market) if market else None


def _infer_market(codes: list[str], source: str) -> str | None:
    """Use the engine's market rules without its default for unknown instruments."""
    markets = set()
    for code in codes:
        symbol = strip_local_prefix(code).strip().upper()
        # Yahoo uses .SS for Shanghai. Bare six-digit codes are unambiguous
        # on the Chinese stock sources, but not on a generic loader.
        if symbol.endswith(".SS") and symbol[:-3].isdigit():
            symbol = symbol[:-3] + ".SH"
        elif source in {"akshare", "tushare", "baostock"} and len(symbol) == 6 and symbol.isdigit():
            markets.add("a_share")
            continue
        markets.add(matched_market(symbol))
    return markets.pop() if len(markets) == 1 else None


def _fetch_benchmark(
    ticker:    str,
    start_date: str,
    end_date:   str,
    interval:   str,
    loader:    Optional[Any] = None,
    allow_fallback: bool = True,
) -> pd.DataFrame:
    """Fetch benchmark OHLCV data.

    Tries the configured source's loader first (when given). Falls back to
    yfinance (single symbol, no auth) when no loader is given or it yields
    no data — unless ``allow_fallback`` is False (offline sources fail
    closed instead of making a network request). Weekly and monthly bars are
    built from daily ones the way the strategy's are (#1479).
    """
    fetch_as = source_interval(interval)
    df = pd.DataFrame()
    if loader is not None:
        try:
            df = _extract_frame(
                loader.fetch([ticker], start_date, end_date, interval=fetch_as),
                ticker,
            )
        except Exception:
            df = pd.DataFrame()
    if df.empty and allow_fallback:
        loader = YfinanceLoader()
        result = loader.fetch([ticker], start_date, end_date, interval=fetch_as)
        df = _extract_frame(result, ticker)
    bars = resample_bars(df, interval).copy(deep=False)
    source = getattr(loader, "name", None)
    if isinstance(source, str) and source:
        bars.attrs["benchmark_source"] = source
    return bars


def _extract_frame(result: Any, ticker: str) -> pd.DataFrame:
    """Normalise a loader fetch result to a single DataFrame."""
    if isinstance(result, dict):
        df = result.get(ticker)
    elif isinstance(result, pd.DataFrame):
        df = result
    else:
        return pd.DataFrame()

    if df is None or (isinstance(df, pd.DataFrame) and df.empty):
        return pd.DataFrame()

    return df
