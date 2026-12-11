"""External references join the same bar-open instants as the strategy."""

import json
from pathlib import Path

import pandas as pd
import pytest

from backtest import runner
from backtest.benchmark import benchmark_from_prices
from backtest.loaders import yahoo_loader, yfinance_loader
from backtest.loaders.base import loader_cache_put
from src.research_lab.execution import freeze_run, trial


def _prices(opens, closes, index):
    return pd.DataFrame(
        {
            "open": opens,
            "high": [max(o, c) for o, c in zip(opens, closes)],
            "low": [min(o, c) for o, c in zip(opens, closes)],
            "close": closes,
            "volume": 1000,
        },
        index=index,
    )


def _stub_history(monkeypatch, stock, benchmark, interval):
    calls = []

    def get_chart(code, **kwargs):
        assert code == "AAPL.US"
        assert kwargs["interval"] == interval
        calls.append("Yahoo")
        records = stock.assign(
            trade_date=stock.index.map(lambda ts: int(ts.timestamp()))
        )
        return records.to_dict("records"), "USD"

    def ticker_history(ticker, **kwargs):
        assert ticker.ticker == "SPY"
        assert kwargs["interval"] == interval
        calls.append("yfinance")
        return benchmark.rename(columns=str.capitalize)

    monkeypatch.setattr(yahoo_loader.yahoo_client, "get_chart", get_chart)
    monkeypatch.setattr(yfinance_loader.yf.Ticker, "history", ticker_history)
    return calls


def _run(root, config):
    (root / "code").mkdir(parents=True)
    (root / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (root / "code/signal_engine.py").write_text(
        "class SignalEngine:\n"
        "    def generate(self, data_map):\n"
        "        return {code: frame['close'] * 0 + 0.5 for code, frame in data_map.items()}\n",
        encoding="utf-8",
    )
    runner.main(root)
    return _read_run(root)


def _read_run(root):
    card = json.loads((root / "run_card.json").read_text(encoding="utf-8"))
    equity = pd.read_csv(root / "artifacts/equity.csv", index_col=0, parse_dates=True)
    return card, equity


def _configure_run(monkeypatch, tmp_path, date, bars, interval="1H"):
    if interval == "1H":
        ny_index = pd.date_range(
            f"{date} 09:30", periods=bars, freq="1h", tz="America/New_York"
        )
    else:
        ny_index = pd.bdate_range(date, periods=bars, tz="America/New_York")
    utc_index = ny_index.tz_convert("UTC")
    stock_closes = [100, 102, 101, 103, 106, 104, 105][:bars]
    bench_closes = list(range(101, 101 + bars))
    stock = _prices([100] * bars, stock_closes, utc_index)
    benchmark = _prices(list(range(100, 100 + bars)), bench_closes, ny_index)

    monkeypatch.setenv("VIBE_TRADING_ALLOWED_RUN_ROOTS", str(tmp_path))
    monkeypatch.setenv("VIBE_TRADING_DATA_CACHE", "0")
    config = {
        "codes": ["AAPL.US"],
        "source": "auto",
        "benchmark": "auto",
        "start_date": date,
        "end_date": str(ny_index[-1].date()),
        "interval": interval,
        "initial_cash": 10000,
        "slippage_us": 0,
    }
    return config, stock, benchmark


def _check_intraday_run(root, card, equity, stock, benchmark):
    dates = stock.index.tz_localize(None)
    assert card["data_sources"] == ["yahoo"]
    assert equity.index.tolist() == dates.tolist()

    # Own signal buys 50 shares at 100 on the second open, then holds.
    account = [10000] + [5000 + 50 * close for close in stock["close"].iloc[1:]]
    assert equity["equity"].tolist() == account
    # The external benchmark buys 100 units at its own first open of 100.
    bench_marks = (100 * benchmark["close"]).tolist()
    assert equity["benchmark_equity"].tolist() == pytest.approx(bench_marks)
    benchmark_return = (bench_marks[-1] / 10000) - 1
    assert card["metrics"]["benchmark_kind"] == "external"
    assert card["metrics"]["benchmark_return"] == pytest.approx(benchmark_return)
    assert card["metrics"]["excess_return"] == pytest.approx(
        (account[-1] / 10000) - 1 - benchmark_return,
        abs=1e-8,
    )

    reference = card["benchmark_input"]
    assert reference["source"] == "yfinance"
    assert reference["source_timezone"] == "America/New_York"
    assert reference["evaluation_timezone"] == "UTC"
    assert reference["timestamp_basis"] == "bar_open"
    saved = pd.read_csv(root / reference["path"], index_col=0, parse_dates=True)
    pd.testing.assert_frame_equal(
        saved,
        benchmark.loc[:, ["open", "close"]].set_axis(dates),
        check_dtype=False,
        check_names=False,
        check_freq=False,
    )


@pytest.mark.parametrize(
    ("date", "offset_hours", "bars"),
    [("2026-01-05", 5, 7), ("2026-07-06", 4, 7), ("2026-01-05", 5, 3)],
    ids=[
        "winter-false-overlap",
        "summer-false-overlap",
        "short-session-no-raw-overlap",
    ],
)
def test_auto_intraday_benchmark_joins_same_instant(
    tmp_path, monkeypatch, date, offset_hours, bars
):
    config, stock, benchmark = _configure_run(monkeypatch, tmp_path, date, bars)
    assert stock.index[0].hour - benchmark.index[0].hour == offset_hours
    assert stock.index[0] == benchmark.index[0]
    calls = _stub_history(monkeypatch, stock, benchmark, "1h")

    root = tmp_path / "baseline"
    card, equity = _run(root, config)

    assert calls == ["Yahoo", "yfinance"]
    _check_intraday_run(root, card, equity, stock, benchmark)


def test_daily_benchmark_keeps_session_dates(tmp_path, monkeypatch):
    config, stock, benchmark = _configure_run(
        monkeypatch, tmp_path, "2026-01-05", 5, interval="1D"
    )
    _stub_history(monkeypatch, stock, benchmark, "1d")

    card, equity = _run(tmp_path / "baseline", config)

    assert (
        equity.index.tolist()
        == stock.index.tz_convert("America/New_York").tz_localize(None).tolist()
    )
    assert card["metrics"]["benchmark_return"] == pytest.approx(0.05)
    assert equity["benchmark_equity"].tolist() == pytest.approx(
        [10100, 10200, 10300, 10400, 10500]
    )
    reference = card["benchmark_input"]
    assert "evaluation_timezone" not in reference


def test_cached_intraday_benchmark_keeps_the_cold_run_clock(tmp_path, monkeypatch):
    config, stock, benchmark = _configure_run(monkeypatch, tmp_path, "2026-01-05", 7)
    calls = _stub_history(monkeypatch, stock, benchmark, "1h")
    monkeypatch.setenv("VIBE_TRADING_DATA_CACHE", "1")
    monkeypatch.setenv("VIBE_TRADING_DATA_CACHE_ROOT", str(tmp_path / "cache"))

    cache_key = {
        "timeframe": "1H",
        "start_date": config["start_date"],
        "end_date": config["end_date"],
        "fields": None,
    }
    # Legacy cache writer saved both naive indexes, but neither clock stamp.
    loader_cache_put(
        source="yahoo",
        symbol="AAPL.US",
        frame=stock.tz_localize(None),
        **cache_key,
    )
    loader_cache_put(
        source="yfinance",
        symbol="SPY",
        frame=benchmark.tz_localize(None),
        **cache_key,
    )

    first = tmp_path / "cold-benchmark"
    first_card, first_equity = _run(first, config)
    _check_intraday_run(first, first_card, first_equity, stock, benchmark)
    # The existing Yahoo cache is already UTC. Old yfinance data needs its
    # original label zone recovered from a new observation.
    assert calls == ["yfinance"]
    calls.clear()

    warm = tmp_path / "warm"
    warm_card, warm_equity = _run(warm, config)
    _check_intraday_run(warm, warm_card, warm_equity, stock, benchmark)
    assert calls == []
    assert warm_card["benchmark_input"] == first_card["benchmark_input"]
    pd.testing.assert_frame_equal(warm_equity, first_equity)


def test_frozen_intraday_trials_reuse_the_evaluation_clock(tmp_path, monkeypatch):
    config, stock, benchmark = _configure_run(monkeypatch, tmp_path, "2026-07-06", 7)
    _stub_history(monkeypatch, stock, benchmark, "1h")
    root = tmp_path / "baseline"
    baseline_card, baseline_equity = _run(root, config)
    _, manifest, _, _ = freeze_run(root, tmp_path / "study")

    full = trial(manifest.parent.parent, "full", config, manifest)
    full_root = Path(full["run_dir"])
    full_card, full_equity = _read_run(full_root)
    assert full_card["benchmark_input"] == baseline_card["benchmark_input"]
    pd.testing.assert_frame_equal(full_equity, baseline_equity)
    assert (full_root / full_card["benchmark_input"]["path"]).read_bytes() == (
        root / baseline_card["benchmark_input"]["path"]
    ).read_bytes()
    _, refrozen_manifest, _, _ = freeze_run(full_root, tmp_path / "refrozen")
    refrozen = json.loads(refrozen_manifest.read_text(encoding="utf-8"))[
        "benchmark_input"
    ]
    assert (
        refrozen == json.loads(manifest.read_text(encoding="utf-8"))["benchmark_input"]
    )

    count = 3
    cropped = trial(
        manifest.parent.parent,
        "clipped",
        {**config, "end_date": stock.index[count - 1].tz_localize(None).isoformat()},
        manifest,
    )
    cropped_root = Path(cropped["run_dir"])
    cropped_card, cropped_equity = _read_run(cropped_root)
    _check_intraday_run(
        cropped_root,
        cropped_card,
        cropped_equity,
        stock.iloc[:count],
        benchmark.iloc[:count],
    )


@pytest.mark.parametrize(
    ("strategy_clocks", "reference_basis"),
    [
        ([{}], "bar_open"),
        ([{"timezone": "UTC"}], "bar_open"),
        ([{"timezone": "UTC", "timestamp_basis": "bar_close"}], "bar_open"),
        ([{"timezone": "UTC", "timestamp_basis": "bar_open"}], "bar_close"),
        (
            [
                {"timezone": "UTC", "timestamp_basis": "bar_open"},
                {"timezone": "America/New_York", "timestamp_basis": "bar_open"},
            ],
            "bar_open",
        ),
    ],
    ids=[
        "unknown",
        "unknown-basis",
        "strategy-bar-close",
        "reference-bar-close",
        "mixed",
    ],
)
def test_legacy_clock_labels_are_not_reported_as_verified(
    strategy_clocks, reference_basis
):
    dates = pd.date_range("2026-01-05 09:30", periods=3, freq="1h")
    prices = _prices([100, 101, 102], [101, 102, 103], dates)
    frames = [prices.copy() for _ in strategy_clocks]
    for frame, clock in zip(frames, strategy_clocks):
        frame.attrs.update(clock)
    prices.attrs.update(timezone="America/New_York", timestamp_basis=reference_basis)
    original = benchmark_from_prices("SPY", prices)
    result = original.on_evaluation_clock(dates, frames, "1H")

    assert result is original
    assert "evaluation_timezone" not in result.provenance
    assert result.normalized_equity_over(dates).tolist() == pytest.approx(
        [1.01, 1.02, 1.03]
    )


def _four_hour_inputs(monkeypatch, tmp_path, first_day, last_day):
    dates = pd.bdate_range(first_day, last_day)
    ny_index = pd.DatetimeIndex(
        [f"{day.date()} {hour:02}:30" for day in dates for hour in range(9, 16)],
        tz="America/New_York",
    )
    count = len(ny_index)
    stock = _prices(
        [100] * count, list(range(100, 100 + count)), ny_index.tz_convert("UTC")
    )
    benchmark = _prices(
        list(range(100, 100 + count)), list(range(101, 101 + count)), ny_index
    )
    monkeypatch.setenv("VIBE_TRADING_ALLOWED_RUN_ROOTS", str(tmp_path))
    monkeypatch.setenv("VIBE_TRADING_DATA_CACHE", "0")
    config = {
        "codes": ["AAPL.US"],
        "source": "auto",
        "benchmark": "auto",
        "start_date": first_day,
        "end_date": last_day,
        "interval": "4H",
        "initial_cash": 10000,
        "slippage_us": 0,
    }
    return config, stock, benchmark


def _assert_four_hour_ledger(root, card, equity, benchmark_closes):
    assert card["data_sources"] == ["yahoo"]
    assert card["metrics"]["benchmark_kind"] == "external"
    assert card["metrics"]["benchmark_ticker"] == "SPY"
    assert card["metrics"]["benchmark_return"] == pytest.approx(
        benchmark_closes[-1] / 100 - 1
    )
    assert equity["benchmark_equity"].tolist() == pytest.approx(
        [100 * close for close in benchmark_closes]
    )
    assert equity["equity"].tolist() == [10000] + [
        5000 + 50 * (close - 1) for close in benchmark_closes[1:]
    ]
    provenance = card["benchmark_input"]
    assert provenance["source"] == "yfinance"
    assert provenance["source_timezone"] == "America/New_York"
    assert provenance["evaluation_timezone"] == "UTC"
    assert provenance["aggregation_input_interval"] == "1H"
    assert provenance["timestamp_basis"] == "bar_open"
    prepared = pd.read_csv(root / provenance["path"], index_col=0, parse_dates=True)
    assert prepared.index.tolist() == equity.index.tolist()
    assert prepared["open"].tolist() == [100] + benchmark_closes[:-1]
    assert prepared["close"].tolist() == benchmark_closes


@pytest.mark.parametrize(
    ("first_day", "last_day", "benchmark_closes"),
    [
        ("2026-01-05", "2026-01-06", [102, 106, 107, 109, 113, 114]),
        ("2026-07-06", "2026-07-07", [103, 107, 110, 114]),
        ("2026-03-06", "2026-03-09", [102, 106, 107, 110, 114]),
    ],
    ids=["winter", "summer", "across-dst"],
)
def test_four_hour_yahoo_auto_benchmark_matches_the_execution_buckets(
    tmp_path,
    monkeypatch,
    first_day,
    last_day,
    benchmark_closes,
):
    config, stock, benchmark = _four_hour_inputs(
        monkeypatch, tmp_path, first_day, last_day
    )
    calls = _stub_history(monkeypatch, stock, benchmark, "1h")
    root = tmp_path / "run"
    card, equity = _run(root, config)
    _assert_four_hour_ledger(root, card, equity, benchmark_closes)
    assert card["metrics"]["total_return"] == pytest.approx(0.065)
    assert card["metrics"]["excess_return"] == pytest.approx(-0.075)

    control = tmp_path / "control"
    _, stock_only_equity = _run(control, {**config, "benchmark": None})
    assert calls == ["Yahoo", "yfinance", "Yahoo"]
    pd.testing.assert_frame_equal(
        equity[["equity", "ret", "drawdown"]],
        stock_only_equity[["equity", "ret", "drawdown"]],
    )
    for artifact in (
        "ohlcv_AAPL.US.csv",
        "positions.csv",
        "target_positions.csv",
        "trades.csv",
        "fills.jsonl",
    ):
        assert (root / "artifacts" / artifact).read_bytes() == (
            control / "artifacts" / artifact
        ).read_bytes()


def test_four_hour_yahoo_auto_benchmark_reuses_the_native_hourly_cache(
    tmp_path, monkeypatch
):
    from backtest.loaders.base import loader_cache_path

    config, stock, benchmark = _four_hour_inputs(
        monkeypatch, tmp_path, "2026-01-05", "2026-01-06"
    )
    calls = _stub_history(monkeypatch, stock, benchmark, "1h")
    monkeypatch.setenv("VIBE_TRADING_DATA_CACHE", "1")
    monkeypatch.setenv("VIBE_TRADING_DATA_CACHE_ROOT", str(tmp_path / "cache"))
    root = tmp_path / "cold"
    cold_card, cold_equity = _run(root, config)
    _assert_four_hour_ledger(
        root, cold_card, cold_equity, [102, 106, 107, 109, 113, 114]
    )
    assert calls == ["Yahoo", "yfinance"]
    cache_key = {
        "source": "yfinance",
        "symbol": "SPY",
        "start_date": config["start_date"],
        "end_date": config["end_date"],
    }
    assert loader_cache_path(**cache_key, timeframe="1H").is_file()
    assert not loader_cache_path(**cache_key, timeframe="4H").exists()

    calls.clear()
    warm = tmp_path / "warm"
    warm_card, warm_equity = _run(warm, config)
    _assert_four_hour_ledger(
        warm, warm_card, warm_equity, [102, 106, 107, 109, 113, 114]
    )
    pd.testing.assert_frame_equal(warm_equity, cold_equity)
    assert warm_card["benchmark_input"] == cold_card["benchmark_input"]
    assert calls == []


def test_four_hour_frozen_replay_covers_the_winter_prefix_of_a_dst_transition(
    tmp_path, monkeypatch
):
    config, stock, benchmark = _four_hour_inputs(
        monkeypatch, tmp_path, "2026-03-06", "2026-03-09"
    )
    calls = _stub_history(monkeypatch, stock, benchmark, "1h")
    root = tmp_path / "run"
    card, equity = _run(root, config)
    study = tmp_path / "study"
    _, manifest, _, _ = freeze_run(root, study)
    full = Path(trial(study, "full", config, manifest)["run_dir"])
    full_card, full_equity = _read_run(full)
    assert full_card["benchmark_input"] == card["benchmark_input"]
    pd.testing.assert_frame_equal(full_equity, equity)
    artifact = card["benchmark_input"]["path"]
    assert (full / artifact).read_bytes() == (root / artifact).read_bytes()
    _, refrozen, _, _ = freeze_run(full, tmp_path / "refrozen")
    assert (
        json.loads(refrozen.read_text())["benchmark_input"]
        == json.loads(manifest.read_text())["benchmark_input"]
    )

    prefix_config = {**config, "end_date": "2026-03-06T20:00:00"}
    clipped = Path(trial(study, "clipped", prefix_config, manifest)["run_dir"])
    clipped_card, clipped_equity = _read_run(clipped)
    _assert_four_hour_ledger(clipped, clipped_card, clipped_equity, [102, 106, 107])
    pd.testing.assert_frame_equal(clipped_equity, equity.iloc[:3])
    assert calls == ["Yahoo", "yfinance"]


def test_four_hour_auto_yfinance_fallback_keeps_its_own_strategy_grid(
    tmp_path, monkeypatch
):
    from backtest.loaders import registry

    config, stock, benchmark = _four_hour_inputs(
        monkeypatch, tmp_path, "2026-01-05", "2026-01-06"
    )

    def unavailable_yahoo(code, **kwargs):
        assert code == "AAPL.US"
        return [], "USD"

    def ticker_history(ticker, **kwargs):
        assert kwargs["interval"] == "1h"
        if ticker.ticker == "AAPL":
            return stock.tz_convert("America/New_York").rename(columns=str.capitalize)
        assert ticker.ticker == "SPY"
        return benchmark.rename(columns=str.capitalize)

    monkeypatch.setattr(yahoo_loader.yahoo_client, "get_chart", unavailable_yahoo)
    monkeypatch.setattr(yfinance_loader.yf.Ticker, "history", ticker_history)
    order = registry.get_default_source_order("us_equity")
    order.remove("yfinance")
    order.insert(1, "yfinance")
    try:
        with monkeypatch.context() as routing:
            routing.setenv("MARKET_DATA_ORDER_US_EQUITY", ",".join(order))
            registry.refresh_source_order_overrides()
            card, equity = _run(tmp_path / "run", config)
    finally:
        registry.refresh_source_order_overrides()

    assert card["data_sources"] == ["yfinance"]
    assert card["metrics"]["benchmark_kind"] == "external"
    assert card["metrics"]["benchmark_return"] == pytest.approx(0.14)
    assert equity.index.tolist() == [
        pd.Timestamp(f"2026-01-0{day} {hour:02}:00")
        for day in (5, 6)
        for hour in (8, 12)
    ]
    assert equity["benchmark_equity"].tolist() == pytest.approx(
        [10300, 10700, 11000, 11400]
    )
    assert card["benchmark_input"]["evaluation_timezone"] == "America/New_York"
    assert "aggregation_input_interval" not in card["benchmark_input"]


def test_four_hour_reference_with_unknown_hourly_clock_uses_existing_path(
    tmp_path, monkeypatch
):
    from backtest import benchmark as benchmark_module

    config, stock, benchmark = _four_hour_inputs(
        monkeypatch, tmp_path, "2026-01-05", "2026-01-06"
    )
    calls = _stub_history(monkeypatch, stock, benchmark, "1h")
    fetch = benchmark_module._fetch_benchmark
    requested = []

    def missing_hourly_clock(ticker, start_date, end_date, interval, **kwargs):
        requested.append(interval)
        prices = fetch(ticker, start_date, end_date, interval, **kwargs)
        if interval == "1H":
            prices.attrs.pop("timezone")
        return prices

    monkeypatch.setattr(benchmark_module, "_fetch_benchmark", missing_hourly_clock)
    card, equity = _run(tmp_path / "run", config)

    assert requested == ["1H", "4H"]
    assert calls == ["Yahoo", "yfinance", "yfinance"]
    assert card["metrics"]["benchmark_kind"] == "equal_weight"
    assert card["metrics"]["benchmark_return"] == pytest.approx(0.13)
    assert "benchmark_input" not in card
    assert equity["equity"].iloc[-1] == 10650.0
