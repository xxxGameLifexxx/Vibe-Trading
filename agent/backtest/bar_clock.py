"""Relate provider-native bar-open labels to a mixed portfolio's execution clock."""

from __future__ import annotations

import re
from dataclasses import dataclass

import pandas as pd


def utc_bar_opens(index: pd.DatetimeIndex, zone: str) -> pd.DatetimeIndex:
    """Identify each bar's physical open and return offset-free UTC labels."""
    try:
        aware = (
            index
            if index.tz is not None
            else index.tz_localize(zone, ambiguous="NaT", nonexistent="NaT")
        )
        instants = aware.tz_convert("UTC").tz_localize(None)
    except (TypeError, ValueError, KeyError) as exc:
        raise ValueError(f"cannot interpret bar-open timezone {zone!r}") from exc
    if instants.hasnans or not instants.is_unique:
        raise ValueError(f"bar opens in {zone!r} do not identify distinct instants")
    return instants


@dataclass(frozen=True)
class MixedBarClock:
    """UTC execution calendar and the source labels needed to reproduce it."""

    symbols: tuple[str, ...]
    zones: dict[str, str]

    @classmethod
    def from_frames(cls, frames, symbols, interval, *, frozen_utc=False):
        """Keep verified source zones when execution requires a UTC view."""
        if interval not in {"1m", "5m", "15m", "30m", "1H", "4H"}:
            return None
        zones = {}
        for code, frame in frames.items():
            if frame.attrs.get("timestamp_basis") != "bar_open":
                continue
            zone = (
                str(frame.index.tz)
                if frame.index.tz is not None
                else frame.attrs.get("timezone")
            )
            if isinstance(zone, str) and zone:
                zones[code] = zone
        for code in symbols:
            if code not in zones:
                if frozen_utc:
                    raise ValueError(
                        f"frozen execution symbol {code} lacks a verified bar-open timezone"
                    )
                return None
        clocks = {(zones[code], frames[code].index.tz is None) for code in symbols}
        return cls(tuple(symbols), zones) if frozen_utc or len(clocks) > 1 else None

    def metadata(self):
        """Serialize source-clock evidence independently of aware CSV metadata."""
        return {
            "timezone": "UTC",
            "symbols": list(self.symbols),
            "label_timezones": self.zones,
        }

    @classmethod
    def read(cls, value, available, *, require_symbols=False):
        """Read a recorded clock only when every execution symbol has a declared label zone."""
        if value is None:
            return None
        if not isinstance(value, dict) or value.get("timezone") != "UTC":
            raise ValueError("invalid mixed bar-open execution clock")
        symbols, zones = value.get("symbols"), value.get("label_timezones")
        if (
            not isinstance(symbols, list)
            or (require_symbols and not symbols)
            or not all(isinstance(code, str) for code in symbols)
            or len(set(symbols)) != len(symbols)
            or not isinstance(zones, dict)
            or not set(symbols) <= zones.keys() <= set(available)
            or not all(isinstance(zone, str) and zone for zone in zones.values())
        ):
            raise ValueError(
                "invalid mixed bar-open clock membership or label timezones"
            )
        return cls(tuple(symbols), dict(zones))

    def execution_views(self, data, signals):
        """Bind each signal on its raw calendar before placing rows on UTC."""
        frames, bound = {}, {}
        for code in self.symbols:
            raw = data[code]
            index = utc_bar_opens(raw.index, self.zones[code])
            frames[code] = raw.set_axis(index)
            frames[code].attrs["timezone"] = "UTC"
            bound[code] = signals[code].reindex(raw.index).set_axis(index)
        return frames, bound

    def slice(self, frame, code, start, end, *, benchmark_zone=None):
        """Select by source calendar date or exact execution instant, retaining raw rows.

        The frozen benchmark has already been put on the evaluation clock.
        An unknown strategy-only input still has an unambiguous native date.
        """
        zone = "UTC" if code is None else self.zones.get(code)
        native = frame.index
        if benchmark_zone:
            # Reference bytes use execution labels. Recover the provider day
            # for a date bound that ends before or after midnight UTC.
            aware = native if native.tz is not None else native.tz_localize("UTC")
            native = aware.tz_convert(benchmark_zone)
        first, last = 0, len(frame)
        instants = None
        for value, is_end in ((start, False), (end, True)):
            if re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
                boundary = pd.Timestamp(value)
                # Date-only upper bounds include every native bar that day.
                boundary += pd.Timedelta(days=int(is_end))
                labels = native.tz_localize(None)
                offset = labels.searchsorted(boundary, side="left")
            else:
                if zone is None:
                    raise ValueError(
                        f"cannot clip {code} at an execution instant: supply timezone and "
                        "timestamp_basis=bar_open metadata or use date-only bounds"
                    )
                if instants is None:
                    instants = utc_bar_opens(frame.index, zone)
                boundary = pd.Timestamp(value)
                if boundary.tz is not None:
                    boundary = boundary.tz_convert("UTC").tz_localize(None)
                offset = instants.searchsorted(
                    boundary, side="right" if is_end else "left"
                )
            if is_end:
                last = offset
            else:
                first = offset
        return frame.iloc[first:last]
