"""A two-provider US equity portfolio must spend its cash on a single clock."""

import json
from pathlib import Path

import pandas as pd
import pytest

from backtest import runner
from backtest.bar_clock import MixedBarClock, utc_bar_opens
from backtest.loaders import yahoo_loader, yfinance_loader
from backtest.loaders.registry import (
    get_default_source_order,
    refresh_source_order_overrides,
)
from src.config.accessor import reset_env_config
from src.research_lab.execution import freeze_run, trial


@pytest.fixture
def routing(tmp_path, monkeypatch):
    chain = get_default_source_order("us_equity")
    chain.remove("yfinance")
    chain.insert(1, "yfinance")
    with monkeypatch.context() as overrides:
        overrides.setenv("MARKET_DATA_ORDER_US_EQUITY", ",".join(chain))
        overrides.setenv("VIBE_TRADING_ALLOWED_RUN_ROOTS", str(tmp_path))
        overrides.setenv("VIBE_TRADING_DATA_CACHE", "0")
        refresh_source_order_overrides()
        reset_env_config()
        yield
    refresh_source_order_overrides()
    reset_env_config()


def _baseline(
    root,
    monkeypatch,
    date,
    *,
    missing=False,
    extra=False,
    unknown=None,
    interval="1H",
    native_start="09:30",
):
    native = pd.date_range(
        f"{date} {native_start}", periods=7, freq="1h", tz="America/New_York"
    )
    utc = native.tz_convert("UTC")
    apple = [100, 101, 102, 104, 108, 115, 120]
    microsoft = [100, 99, 98, 96, 94, 92, 90]

    def get_chart(code, **kwargs):
        assert kwargs["interval"] == "1h"
        if code == "MSFT.US" or code == unknown:
            return [], "USD"
        assert code in {"AAPL.US", "GOOG.US"}
        dates = utc if code == "AAPL.US" else utc + pd.Timedelta(minutes=10)
        return [
            {
                "trade_date": int(ts.timestamp()),
                "open": 100,
                "high": max(100, close),
                "low": min(100, close),
                "close": close,
                "volume": 10000,
            }
            for ts, close in zip(dates, apple)
        ], "USD"

    def history(symbol):
        assert symbol in {"MSFT", "SPY", "GOOG"}
        prices = microsoft if symbol == "MSFT" else list(range(101, 108))
        frame = pd.DataFrame(
            {
                "Open": 100,
                "High": [max(100, p) for p in prices],
                "Low": [min(100, p) for p in prices],
                "Close": prices,
                "Volume": 10000,
            },
            index=native,
        )
        if symbol == unknown or f"{symbol}.US" == unknown:
            frame.index = native.tz_localize(None)
        if missing and symbol == "MSFT":
            return frame.drop(index=native[2])
        return frame

    monkeypatch.setattr(yahoo_loader.yahoo_client, "get_chart", get_chart)

    def ticker_history(ticker, **kwargs):
        assert kwargs["interval"] == "1h"
        return history(ticker.ticker)

    monkeypatch.setattr(yfinance_loader.yf.Ticker, "history", ticker_history)
    if unknown:
        # Current yfinance merges aware and naive history indexes inside
        # download(). Model a provider download that omitted its original zone.
        def download(tickers, **kwargs):
            assert kwargs["interval"] == "1h"
            if isinstance(tickers, list):
                return history(tickers[0]) if len(tickers) == 1 else pd.DataFrame()
            return history(tickers)

        monkeypatch.setattr(yfinance_loader.yf, "download", download)
    (root / "code").mkdir(parents=True)
    strategy = (
        "class SignalEngine:\n"
        "    def generate(self, data_map):\n"
        f"        first_hours = {{'AAPL.US': {utc[0].hour}, 'MSFT.US': {native[0].hour}}}\n"
        "        signals = {}\n"
        "        for code, hour in first_hours.items():\n"
        "            if code not in data_map:\n"
        "                continue\n"
        "            frame = data_map[code]\n"
        "            trigger = frame['close'] * 0 + (frame.index.hour == hour)\n"
        "            signals[code] = trigger.cummax()\n"
    )
    if missing:
        strategy += "            if code == 'AAPL.US':\n                signals[code] = trigger\n"
    (root / "code/signal_engine.py").write_text(strategy + "        return signals\n")
    config = {
        "codes": ["AAPL.US", "MSFT.US"] + (["GOOG.US"] if extra else []),
        "source": "auto",
        "benchmark": None if missing else "auto",
        "start_date": date,
        "end_date": str(max(utc[-1].date(), native[-1].date())),
        "interval": interval,
        "initial_cash": 10000,
        "slippage_us": 0,
        "position_adjustment": "rebalance" if missing else "hold",
    }
    (root / "config.json").write_text(json.dumps(config))
    runner.main(root)
    return config, utc.tz_localize(None), native.tz_localize(None)


def _json(path):
    return json.loads(path.read_text())


def _equity(root):
    return pd.read_csv(root / "artifacts/equity.csv", index_col=0, parse_dates=True)


def _fills(root):
    return [
        json.loads(line)
        for line in (root / "artifacts/fills.jsonl").read_text().splitlines()
    ]


@pytest.mark.parametrize("date", ["2026-01-05", "2026-07-06"])
def test_orders_share_the_open_and_funding(tmp_path, monkeypatch, routing, date):
    root = tmp_path / "baseline"
    _, utc, native = _baseline(root, monkeypatch, date)
    card = _json(root / "run_card.json")
    assert card["data_sources"] == ["yahoo", "yfinance"]
    assert card["execution_clock"] == {
        "timezone": "UTC",
        "symbols": ["AAPL.US", "MSFT.US"],
        "label_timezones": {"AAPL.US": "UTC", "MSFT.US": "America/New_York"},
    }
    assert not card.get("calendar_timezones")
    for code, expected in (("AAPL.US", utc), ("MSFT.US", native)):
        frame = pd.read_csv(
            root / f"artifacts/ohlcv_{code}.csv", index_col=0, parse_dates=True
        )
        assert frame.index.tolist() == expected.tolist()
    equity = _equity(root)
    assert equity.index.tolist() == utc.tolist()
    assert equity["equity"].tolist() == [
        10000,
        10000,
        10000,
        10000,
        10100,
        10350,
        10500,
    ]
    assert equity["benchmark_equity"].tolist() == pytest.approx(
        list(range(10100, 10800, 100))
    )
    assert card["benchmark_input"]["evaluation_timezone"] == "UTC"
    assert card["metrics"]["excess_return"] == pytest.approx(-0.02)
    fills = [
        (
            f["symbol"],
            f["signed_quantity"],
            f["execution_price"],
            pd.Timestamp(f["timestamp"]),
        )
        for f in _fills(root)
    ]
    assert fills == [
        ("AAPL.US", 50, 100, utc[1]),
        ("MSFT.US", 50, 100, utc[1]),
        ("AAPL.US", -50, 120, utc[-1]),
        ("MSFT.US", -50, 90, utc[-1]),
    ]
    for filename in ("positions.csv", "target_positions.csv"):
        frame = pd.read_csv(
            root / "artifacts" / filename, index_col=0, parse_dates=True
        )
        assert frame.index.tolist() == utc.tolist()


def test_missing_msft_open_is_only_carried_for_valuation(
    tmp_path, monkeypatch, routing
):
    root = tmp_path / "baseline"
    _, utc, _ = _baseline(root, monkeypatch, "2026-01-05", missing=True)
    equity = _equity(root)
    assert equity.index.tolist() == utc.tolist()
    fills = _fills(root)
    assert [f["symbol"] for f in fills if f["bar_idx"] == 2] == ["AAPL.US"]
    assert equity["equity"].iloc[2] == 5000 + 50 * 99
    assert any(
        f["symbol"] == "MSFT.US" and f["signed_quantity"] > 0 and f["bar_idx"] == 3
        for f in fills
    )
    # Basket opens on the first bar of each source and carries MSFT's second close.
    assert equity["benchmark_equity"].iloc[2] == pytest.approx(
        10000 * (1 + (102 / 101 - 1) / 2)
    )


def test_frozen_trials_use_execution_bounds_and_raw_strategy_hours(
    tmp_path, monkeypatch, routing
):
    root = tmp_path / "baseline"
    config, utc, native = _baseline(root, monkeypatch, "2026-01-05", extra=True)
    card = _json(root / "run_card.json")
    study = tmp_path / "study"
    _, manifest, calendar, _ = freeze_run(root, study, use_evaluation_calendar=True)
    metadata = _json(manifest)
    assert calendar.tolist() == utc.tolist()
    assert metadata["execution_clock"] == card["execution_clock"]
    assert metadata["execution_clock"]["symbols"] == ["AAPL.US", "MSFT.US"]
    assert metadata["execution_clock"]["label_timezones"]["GOOG.US"] == "UTC"
    assert all("timezone" not in entry for entry in metadata["frames"].values())

    full = Path(trial(study, "full", config, manifest)["run_dir"])
    for name in (
        "equity.csv",
        "positions.csv",
        "target_positions.csv",
        "fills.jsonl",
        "benchmark_prices.csv",
        *[f"ohlcv_{code}.csv" for code in config["codes"]],
    ):
        assert (full / "artifacts" / name).read_bytes() == (
            root / "artifacts" / name
        ).read_bytes()
    _, again, full_calendar, _ = freeze_run(full, tmp_path / "again")
    assert full_calendar.tolist() == utc.tolist()
    for field in ("execution_clock", "frames", "benchmark_input"):
        assert _json(again)[field] == metadata[field]

    # Timed bounds are real instants. Enter an explicit offset at the lower
    # bound, then a different explicit offset at the upper bound.
    clipped_config = {
        **config,
        "start_date": "2026-01-05T11:30:00-05:00",
        "end_date": "2026-01-05T19:30:00+00:00",
    }
    clipped = Path(trial(study, "clipped", clipped_config, manifest)["run_dir"])
    cash = _equity(clipped)
    assert cash.index.tolist() == utc[2:6].tolist()
    assert cash["equity"].tolist() == [10000] * 4
    assert cash["benchmark_equity"].tolist() == pytest.approx(
        list(range(10300, 10700, 100))
    )
    assert _fills(clipped) == []
    snapshot = clipped / "snapshot"
    for code, expected in (
        ("MSFT.US", native[2:6]),
        ("AAPL.US", utc[2:6]),
        ("GOOG.US", utc[2:5] + pd.Timedelta(minutes=10)),
    ):
        entry = _json(snapshot / "manifest.json")["frames"][code]
        for path in (snapshot / entry["path"], clipped / f"artifacts/ohlcv_{code}.csv"):
            assert (
                pd.read_csv(path, index_col=0, parse_dates=True).index.tolist()
                == expected.tolist()
            )


def test_mixed_clock_date_only_cuts_in_source_day():
    clock = MixedBarClock(("a", "b"), {"a": "Asia/Tokyo", "b": "UTC"})
    native = pd.date_range("2026-01-05 08:00", periods=4, freq="1h")
    frame = pd.DataFrame({"close": range(4)}, index=native)
    sliced = clock.slice(frame, "a", "2026-01-05", "2026-01-05T00:00:00Z")
    assert sliced.index.tolist() == native[:2].tolist()


@pytest.mark.parametrize("wall_time", ["2026-11-01 01:30", "2026-03-08 02:30"])
def test_unresolvable_local_open_fails_without_selecting_a_dst_fold(wall_time):
    with pytest.raises(ValueError, match="distinct instants"):
        utc_bar_opens(pd.DatetimeIndex([wall_time]), "America/New_York")


def test_reference_with_unknown_label_zone_uses_the_basket(
    tmp_path, monkeypatch, routing
):
    root = tmp_path / "baseline"
    _baseline(root, monkeypatch, "2026-01-05", unknown="SPY")
    card = _json(root / "run_card.json")
    assert card["metrics"]["benchmark_kind"] == "equal_weight"
    assert "benchmark_input" not in card
    assert any(
        "no verified bar-open instants" in warning and "equal-weight basket" in warning
        for warning in card["warnings"]
    )
    assert _equity(root)["equity"].iloc[-1] == 10500


def test_unclocked_strategy_input_requires_native_date_bounds(
    tmp_path, monkeypatch, routing
):
    root = tmp_path / "baseline"
    config, _, native = _baseline(
        root, monkeypatch, "2026-01-05", extra=True, unknown="GOOG.US"
    )
    study = tmp_path / "study"
    _, manifest, _, _ = freeze_run(root, study)
    assert "GOOG.US" not in _json(manifest)["execution_clock"]["label_timezones"]
    full = Path(trial(study, "full", config, manifest)["run_dir"])
    extra = pd.read_csv(
        full / "artifacts/ohlcv_GOOG.US.csv", index_col=0, parse_dates=True
    )
    assert extra.index.tolist() == native.tolist()
    with pytest.raises(ValueError, match=r"GOOG.US.*timezone.*bar_open.*date-only"):
        trial(study, "clipped", {**config, "end_date": "2026-01-05T18:30:00"}, manifest)

    subset = Path(
        trial(
            study,
            "two-known",
            {
                **config,
                "codes": ["AAPL.US", "MSFT.US"],
                "end_date": "2026-01-05T18:30:00",
            },
            manifest,
        )["run_dir"]
    )
    child_manifest = _json(subset / "snapshot/manifest.json")
    assert set(child_manifest["frames"]) == {"AAPL.US", "MSFT.US"}
    assert not (
        subset / "snapshot" / _json(manifest)["frames"]["GOOG.US"]["path"]
    ).exists()
    assert _equity(subset)["equity"].tolist() == [10000, 10000, 10000, 10000, 10100]


def test_different_native_four_hour_buckets_keep_their_utc_starts(
    tmp_path, monkeypatch, routing
):
    root = tmp_path / "baseline"
    _baseline(root, monkeypatch, "2026-01-05", interval="4H")
    day = pd.Timestamp("2026-01-05")
    expected = [day + pd.Timedelta(hours=h) for h in (12, 13, 16, 17, 20)]
    assert _equity(root).index.tolist() == expected
    for code, hours in (("AAPL.US", [12, 16, 20]), ("MSFT.US", [8, 12])):
        raw = pd.read_csv(
            root / f"artifacts/ohlcv_{code}.csv", index_col=0, parse_dates=True
        )
        assert list(raw.index.hour) == hours


def test_date_only_reference_uses_its_original_day_across_utc_midnight(
    tmp_path, monkeypatch, routing
):
    root = tmp_path / "baseline"
    config, utc, native = _baseline(
        root, monkeypatch, "2026-01-05", native_start="16:30"
    )
    study = tmp_path / "study"
    _, manifest, _, _ = freeze_run(root, study)
    sliced = Path(
        trial(study, "one-source-day", {**config, "end_date": "2026-01-05"}, manifest)[
            "run_dir"
        ]
    )
    equity = _equity(sliced)
    assert (
        equity.index.tolist() == utc.tolist()
    )  # MSFT's seven opens belong to Jan 5 in New York.
    assert equity["benchmark_equity"].tolist() == pytest.approx(
        list(range(10100, 10800, 100))
    )
    for code, expected in (("MSFT.US", native), ("AAPL.US", utc[:3])):
        raw = pd.read_csv(
            sliced / f"artifacts/ohlcv_{code}.csv", index_col=0, parse_dates=True
        )
        assert raw.index.tolist() == expected.tolist()


def test_frozen_subset_keeps_reference_and_positions_on_parent_clock(
    tmp_path, monkeypatch, routing
):
    root = tmp_path / "baseline"
    config, utc, _ = _baseline(root, monkeypatch, "2026-01-05")
    study = tmp_path / "study"
    _, manifest, _, _ = freeze_run(root, study)
    subset = Path(
        trial(study, "one-symbol", {**config, "codes": ["MSFT.US"]}, manifest)[
            "run_dir"
        ]
    )
    equity = _equity(subset)
    assert equity.index.tolist() == utc.tolist()
    assert equity["equity"].tolist() == [10000, 9900, 9800, 9600, 9400, 9200, 9000]
    assert equity["benchmark_equity"].tolist() == pytest.approx(
        list(range(10100, 10800, 100))
    )
    _, refrozen, _, _ = freeze_run(subset, tmp_path / "one-refrozen")
    assert _json(refrozen)["execution_clock"] == {
        "timezone": "UTC",
        "symbols": ["MSFT.US"],
        "label_timezones": {"MSFT.US": "America/New_York"},
    }


def test_frozen_timed_start_and_date_only_end_use_actual_coverage(
    tmp_path, monkeypatch, routing
):
    from backtest.frozen import load_frozen_frames
    from src.config.accessor import get_env_config
    from src.tools.path_utils import FileRoots

    root = tmp_path / "baseline"
    config, utc, _ = _baseline(root, monkeypatch, "2026-01-05", native_start="16:30")
    study = tmp_path / "study"
    _, manifest, _, _ = freeze_run(root, study)
    settings = {
        **config,
        "frozen_data_manifest": str(manifest),
        "start_date": "2026-01-05T23:00",
        "end_date": "2026-01-05",
    }
    runner.BacktestConfigSchema(**settings)
    roots = FileRoots.from_config(get_env_config().api)
    frames, _ = load_frozen_frames(str(manifest), settings, roots=roots)
    assert frames["AAPL.US"].index.tolist() == [utc[2]]
    assert list(frames["MSFT.US"].index.hour) == [18, 19, 20, 21, 22]

    empty = {**settings, "start_date": "2026-01-06T23:00"}
    runner.BacktestConfigSchema(**empty)
    with pytest.raises(ValueError, match="no bars in the requested window"):
        load_frozen_frames(str(manifest), empty, roots=roots)
    for invalid in (
        {**settings, "frozen_data_manifest": None},
        {**settings, "end_date": "2026-01-06T00:00:00Z"},
        {**settings, "start_date": "2026-01-06"},
    ):
        with pytest.raises(ValueError):
            runner.BacktestConfigSchema(**invalid)


def test_sparse_signals_are_bound_before_utc_conversion():
    utc = pd.date_range("2026-01-05 14:30", periods=4, freq="1h")
    native = utc.tz_localize("UTC").tz_convert("America/New_York").tz_localize(None)
    a = pd.DataFrame({"close": range(4)}, index=utc)
    b = pd.DataFrame({"close": range(4)}, index=native)
    b.attrs.update(timezone="America/New_York", timestamp_basis="bar_open")
    signal = pd.Series([0.25, 0.75], index=native[[0, 2]])
    clock = MixedBarClock(("a", "b"), {"a": "UTC", "b": "America/New_York"})
    frames, signals = clock.execution_views(
        {"a": a, "b": b}, {"a": a["close"], "b": signal}
    )
    assert frames["b"].index.equals(utc)
    pd.testing.assert_series_equal(
        signals["b"],
        pd.Series([0.25, float("nan"), 0.75, float("nan")], index=utc),
        check_freq=False,
    )
    assert signal.index.tolist() == native[[0, 2]].tolist()
    assert b.index.equals(native) and b.attrs["timezone"] == "America/New_York"


def test_warmup_boundary_uses_the_offset_on_an_exact_instant(
    tmp_path, monkeypatch, routing
):
    root = tmp_path / "baseline"
    config, utc, _ = _baseline(root, monkeypatch, "2026-01-05")
    config["evaluation_start_date"] = "2026-01-05T11:30:00-05:00"
    (root / "config.json").write_text(json.dumps(config))
    runner.main(root)
    equity = _equity(root)
    assert equity.index.tolist() == utc[2:].tolist()
    assert equity["equity"].tolist() == [10000, 10000, 10100, 10350, 10500]
    assert equity["benchmark_equity"].tolist() == pytest.approx(
        list(range(10300, 10800, 100))
    )
