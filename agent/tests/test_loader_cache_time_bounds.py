"""Cache ranges preserve the boundaries that the loader received."""

import pandas as pd
import pytest

from backtest.loaders import base, local_loader


@pytest.mark.parametrize("field", ["start_date", "end_date"])
def test_cache_key_retains_the_complete_boundary(field: str) -> None:
    args = dict(
        source="local",
        symbol="AAPL.US",
        timeframe="30m",
        start_date="2026-01-05",
        end_date="2026-01-06",
    )
    day = args[field]
    bounds = [
        day,
        f"{day}T00:00:00",
        f"{day}T10:30:00",
        f"{day}T10:31:00",
        f"{day}T10:30:01",
        f"{day}T10:30:00.000000001",
        f"{day}T10:30:00-04:00",
        f"{day}T10:30:00-05:00",
    ]
    keys = {base.make_loader_cache_key(**{**args, field: bound}) for bound in bounds}
    assert len(keys) == len(bounds)


def test_local_timed_read_and_whole_day_use_separate_entries(tmp_path, monkeypatch):
    day = "2026-01-05"
    rows = pd.date_range(f"{day} 09:30", periods=8, freq="30min")
    source = tmp_path / "bars.csv"
    pd.DataFrame(
        {
            "date": rows,
            "open": 100,
            "high": 101,
            "low": 99,
            "close": 100,
            "volume": 10,
        }
    ).to_csv(source, index=False)
    entry = {"symbol": "AAPL.US", "type": "csv", "path": str(source)}
    monkeypatch.setattr(local_loader, "_load_config", lambda: {"sources": [entry]})
    monkeypatch.setattr(base, "loader_cache_enabled", lambda: True)
    monkeypatch.setattr(base, "loader_cache_root", lambda: tmp_path / "cache")
    loader = local_loader.DataLoader()

    def fetch(start, end):
        return loader.fetch(["AAPL.US"], start, end, interval="30m")["AAPL.US"]

    start, end = f"{day} 10:30", f"{day} 13:00"
    assert fetch(start, end).index.tolist() == rows[2:].tolist()
    assert fetch(day, day).index.tolist() == rows.tolist()

    def unexpected_read(*args):
        pytest.fail("a repeated range must use its settled cache entry")

    monkeypatch.setitem(local_loader._READERS, "csv", unexpected_read)
    assert fetch(day, day).index.tolist() == rows.tolist()
    assert fetch(start, end).index.tolist() == rows[2:].tolist()


def test_old_date_key_cannot_supply_a_truncated_window(tmp_path, monkeypatch):
    monkeypatch.setattr(base, "loader_cache_enabled", lambda: True)
    monkeypatch.setattr(base, "loader_cache_root", lambda: tmp_path)
    args = dict(
        source="local",
        symbol="AAPL.US",
        timeframe="30m",
        start_date="2026-01-05",
        end_date="2026-01-05",
        fields=None,
    )
    # A v9 timed request wrote its partial result under this calendar-date key.
    with monkeypatch.context() as legacy:
        legacy.setattr(base, "_LOADER_CACHE_VERSION", 9)
        base.loader_cache_put(**args, frame=pd.DataFrame({"close": [100.0]}))
        path = base.loader_cache_path(**args)
        assert path.is_file()
    assert base.loader_cache_get(**args) is None
    assert path.is_file()
