"""Translate sparse SEC facts into PIT-safe daily fundamental panels.

The loader's core invariant is point-in-time safety: values become visible on
their SEC ``filed`` date, never on ``period_end``. Phase 1 implements the SEC
branch only. ``freq="ttm"`` uses a pragmatic Phase-1 approximation: known
income-statement and cash-flow concepts are rolling four-quarter sums keyed by
``period_end`` and anchored by the latest ``filed`` date in the rolling window.
Balance-sheet concepts use the latest quarterly value. Weighted-average
diluted shares use the latest filed count for the requested annual or quarterly
span, with ``ttm`` using the quarterly count. SEC companyfacts can mix
true-quarter, year-to-date, and annual facts, so upstream schema normalization
may still be needed for issuer-specific precision.
"""

from __future__ import annotations

import hashlib
import importlib
import logging
import math
from collections.abc import Iterable
from typing import Any

import pandas as pd

from backtest.loaders import sec_edgar_client
from backtest.loaders.base import cached_loader_fetch, validate_date_range
from backtest.loaders.sec_frames import ANNUAL_SPAN_DAYS, QUARTER_SPAN_DAYS

logger = logging.getLogger(__name__)

_VALID_FREQS = {"annual", "quarterly", "ttm"}
_ANNUAL_FORMS = {"10-K"}
_QUARTERLY_FORMS = {"10-Q", "10-K"}
_UNIT_COLUMN_PREFIX = "_sec_unit:"
_UNAVAILABLE_COLUMN_PREFIX = "_sec_unit_unavailable:"

_FLOW_CONCEPTS = {
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "RevenueFromContractWithCustomerIncludingAssessedTax",
    "Revenues",
    "SalesRevenueNet",
    "CostOfGoodsAndServicesSold",
    "CostOfRevenue",
    "GrossProfit",
    "OperatingIncomeLoss",
    "NetIncomeLoss",
    "ProfitLoss",
    "NetCashProvidedByUsedInOperatingActivities",
    "PaymentsToAcquirePropertyPlantAndEquipment",
}


def _extract_concept_series(
    facts: dict[str, Any],
    concepts: list[str],
    freq: str,
    *,
    pit: bool = True,
    nonadditive_duration: bool = False,
) -> pd.DataFrame:
    """Extract a sparse ``period_end``/``filed``/``value`` series.

    Args:
        facts: SEC companyfacts payload.
        concepts: Ordered us-gaap concept aliases to union.
        freq: ``"annual"``, ``"quarterly"``, or ``"ttm"``.
        pit: When true, duplicate ``period_end`` rows keep the earliest filing;
            when false, they keep the latest filing for research mode.
        nonadditive_duration: Select the reported annual or quarterly span
            of a duration value such as weighted-average diluted shares.

    Returns:
        Sparse filings with period end, value, SEC unit and availability.

    Raises:
        ValueError: If ``freq`` is unsupported.
    """
    if freq not in _VALID_FREQS:
        raise ValueError(f"unsupported fundamental freq: {freq}")

    rows: list[dict[str, Any]] = []
    us_gaap = facts.get("facts", {}).get("us-gaap", {})
    for concept_order, concept in enumerate(concepts):
        concept_node = us_gaap.get(concept, {})
        units = concept_node.get("units", {}) if isinstance(concept_node, dict) else {}
        if not isinstance(units, dict):
            continue
        for unit, unit_items in units.items():
            if not isinstance(unit_items, list):
                continue
            for item in unit_items:
                if not isinstance(item, dict):
                    continue
                if not _form_allowed(str(item.get("form", "")), freq):
                    continue
                rows.append(
                    {
                        "period_start": item.get("start"),
                        "period_end": item.get("end"),
                        "filed": item.get("filed"),
                        "value": item.get("val"),
                        "_unit": unit,
                        "_concept_order": concept_order,
                    }
                )

    columns = ["period_end", "filed", "value", "_unit", "_unit_unavailable"]
    if not rows:
        return pd.DataFrame(columns=columns)

    df = pd.DataFrame(rows)
    df["_unit_unavailable"] = False
    df["period_start"] = pd.to_datetime(df["period_start"], errors="coerce").dt.normalize()
    df["period_end"] = pd.to_datetime(df["period_end"], errors="coerce").dt.normalize()
    df["filed"] = pd.to_datetime(df["filed"], errors="coerce").dt.normalize()
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df = df.dropna(subset=["period_end", "filed", "value"])
    if df.empty:
        return pd.DataFrame(columns=columns)

    keep = "first" if pit else "last"
    # In either mode, date ties resolve to the lowest configured alias rank.
    if _is_flow_concept_series(concepts):
        # Duration entries mix true quarters, year-to-date frames sharing the
        # same end date, and full-year frames; summing them blindly double
        # counts. Select by (start, end) span before any dedupe or rolling.
        df = df.dropna(subset=["period_start"])
        df = df.sort_values(
            ["period_start", "period_end", "filed", "_concept_order"],
            ascending=[True, True, True, pit],
        )
        df = df.drop_duplicates(subset=["period_start", "period_end"], keep=keep)
        duration = (df["period_end"] - df["period_start"]).dt.days
        if freq == "annual":
            df = df[duration.between(*ANNUAL_SPAN_DAYS)]
        else:
            df = _quarterly_flow_frames(df, duration, pit=pit)
    else:
        if nonadditive_duration:
            bounds = ANNUAL_SPAN_DAYS if freq == "annual" else QUARTER_SPAN_DAYS
            duration = (df["period_end"] - df["period_start"]).dt.days
            df = df[duration.between(*bounds)]
        df = df.sort_values(
            ["period_end", "filed", "_concept_order"], ascending=[True, True, pit]
        )

    df = df.drop_duplicates(subset=["period_end"], keep=keep).sort_values("period_end")

    if freq == "ttm" and _is_flow_concept_series(concepts):
        df = _to_ttm_flow_series(df)

    return df.loc[:, columns].sort_values("period_end").reset_index(drop=True)


def _quarterly_flow_frames(
    df: pd.DataFrame, duration: pd.Series, *, pit: bool
) -> pd.DataFrame:
    """Return true-quarter flow frames, deriving fiscal Q4 from 10-K full years.

    Filers like AAPL report Q4 only inside the 10-K full-year frame, so a
    missing quarter ending at the fiscal year end is synthesized as
    ``FY - (Q1 + Q2 + Q3)`` once all four inputs have been filed. In PIT mode
    an eligible earlier estimate also takes precedence over a later direct
    disclosure. Direct facts retain priority on ties and in research mode.
    """
    quarters = df[duration.between(*QUARTER_SPAN_DAYS)].copy()
    annuals = df[duration.between(*ANNUAL_SPAN_DAYS)]
    direct_dates = quarters.groupby("period_end")["filed"].min()
    synthesized: list[dict[str, Any]] = []
    earlier_estimates: dict[pd.Timestamp, dict[str, Any]] = {}
    for annual in annuals.to_dict("records"):
        period_end = annual["period_end"]
        direct_filed = direct_dates.get(period_end)
        if direct_filed is not None and not pit:
            continue
        inside = quarters[
            (quarters["period_start"] >= annual["period_start"])
            & (quarters["period_end"] < period_end)
        ]
        if len(inside) != 3:
            continue
        filed = max(annual["filed"], inside["filed"].max())
        if direct_filed is not None and filed >= direct_filed:
            continue
        same_unit = inside["_unit"].eq(annual["_unit"]).all()
        value = annual["value"] - inside["value"].sum() if same_unit else float("nan")
        if direct_filed is not None and not math.isfinite(value):
            continue
        estimate = {
            "period_start": inside["period_end"].max(),
            "period_end": period_end,
            "filed": filed,
            "value": value,
            "_unit": annual["_unit"],
            "_unit_unavailable": not same_unit,
            "_concept_order": annual["_concept_order"],
        }
        if direct_filed is None:
            synthesized.append(estimate)
        else:
            previous = earlier_estimates.get(period_end)
            if previous is None or filed < previous["filed"]:
                earlier_estimates[period_end] = estimate
    if earlier_estimates:
        quarters = quarters[~quarters["period_end"].isin(earlier_estimates)]
        synthesized.extend(earlier_estimates.values())
    if synthesized:
        quarters = pd.concat([quarters, pd.DataFrame(synthesized)], ignore_index=True)
    return quarters


def _ffill_pit(series: pd.DataFrame, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Align the latest filing event, including an explicitly unavailable value.

    Args:
        series: Selected filing events and their unit compatibility status.
        index: Timezone-naive local calendar dates.

    Returns:
        Dense value, SEC unit and availability columns indexed like ``index``.
    """
    events = (
        series.sort_values(["filed", "period_end"])
        .drop_duplicates(subset="filed", keep="last")
        .set_index("filed")
    )
    # Forward-fill event labels so an available value cannot cross a NaN event.
    return events[["value", "_unit", "_unit_unavailable"]].reindex(
        index, method="ffill"
    )


def load_fundamental_panel(
    symbols: list[str],
    fields: list[str],
    start: str,
    end: str,
    freq: str = "ttm",
    pit: bool = True,
    source: str = "auto",
    index: pd.DatetimeIndex | None = None,
) -> dict[str, pd.DataFrame]:
    """Load SEC fundamental fields as dense date-by-symbol panels.

    SEC filing dates and field lookbacks are matched to the target's local
    calendar dates. The facts provide daily visibility. Derived fields can
    read history before the output window, and the panels retain the original
    requested index.

    Args:
        symbols: Tickers to load.
        fields: Unified schema field names, raw or derived.
        start: Inclusive start date.
        end: Inclusive end date.
        freq: ``"annual"``, ``"quarterly"``, or ``"ttm"``.
        pit: True keeps first filed facts per period; false keeps latest filed.
        source: ``"auto"`` or ``"sec"``. Phase 1 routes both to SEC.
        index: Optional target date index. When omitted, calendar days from
            ``start`` through ``end`` are used.

    Returns:
        Mapping ``field -> DataFrame(index=dates, columns=symbols)``.

    Raises:
        ValueError: If source or frequency is unsupported.
        RuntimeError: If the fundamental schema module is unavailable.
    """
    validate_date_range(start, end)
    if freq not in _VALID_FREQS:
        raise ValueError(f"unsupported fundamental freq: {freq}")
    if source not in {"auto", "sec"}:
        raise ValueError("Phase 1 fundamentals loader supports source='auto' or 'sec' only")

    target_index = _target_index(start, end, index)
    schema = _load_schema()
    requested_fields = [_resolve_field_name(schema, field) for field in fields]
    required_raw_fields, history_days, needs_units = _collect_panel_requirements(
        schema, requested_fields
    )
    raw_fields = sorted(required_raw_fields)
    symbol_list = list(symbols)

    # Drop the zone without converting dates. SEC facts are dated by day, and
    # subtracting days on this calendar keeps lag dates stable across DST.
    output_dates = target_index.tz_localize(None).normalize()
    unique_dates = output_dates.dropna().unique()
    calculation_index = unique_dates
    for days in sorted(history_days):
        calculation_index = calculation_index.union(
            unique_dates - pd.Timedelta(days=days)
        )
    calculation_index = calculation_index.sort_values()

    # The calendar tag excludes legacy caches of aligned timestamps. The
    # digest separates requests with the same bounds and different input dates.
    digest = hashlib.sha256(calculation_index.asi8.tobytes()).hexdigest()
    cache_timeframe = (
        f"{freq}:pit={int(pit)}:filed-date:{calculation_index.dtype}:{digest}"
    )
    if not pit:
        cache_timeframe += ":alias-priority-v1"
    if needs_units:
        cache_timeframe += ":derived-units-v1"

    ciks = _resolve_ciks(symbol_list)
    symbol_raw_frames = {
        symbol: _load_symbol_raw_frame(
            symbol=symbol,
            cik=ciks.get(symbol),
            raw_fields=raw_fields,
            schema=schema,
            start=start,
            end=end,
            freq=freq,
            pit=pit,
            index=calculation_index,
            cache_timeframe=cache_timeframe,
            include_units=needs_units,
        )
        for symbol in symbol_list
    }

    panels: dict[str, pd.DataFrame] = {}
    unit_panels: dict[str, pd.DataFrame] = {}
    for field in raw_fields:
        panels[field] = pd.DataFrame(
            {symbol: symbol_raw_frames[symbol][field] for symbol in symbol_list},
            index=calculation_index,
            columns=symbol_list,
        )
        if needs_units:
            unit_panels[field] = pd.DataFrame(
                {
                    symbol: symbol_raw_frames[symbol].get(_UNIT_COLUMN_PREFIX + field)
                    for symbol in symbol_list
                },
                index=calculation_index,
                columns=symbol_list,
            )

    # A fallback can fill an absent direct value. An event blocked by
    # incompatible units must still be unavailable after fallback.
    for field in raw_fields:
        spec = _raw_field_spec(schema, field)
        if spec is None:
            continue
        deps = _spec_get(spec, "dependencies") or ()
        compute = _spec_get(spec, "compute")
        if not callable(compute) or not deps:
            continue
        dep_frames = {str(dep): panels.get(str(dep)) for dep in deps}
        if any(frame is None for frame in dep_frames.values()):
            continue
        fallback = _compute_derived(spec, dep_frames)
        unavailable_column = _UNAVAILABLE_COLUMN_PREFIX + field
        unavailable = pd.DataFrame(
            {
                symbol: symbol_raw_frames[symbol].get(unavailable_column, False)
                for symbol in symbol_list
            },
            index=calculation_index,
            columns=symbol_list,
        ).eq(True)
        keep_reported = panels[field].notna() | unavailable
        if _spec_get(spec, "require_matching_sec_units"):
            units = _matching_sec_unit([unit_panels[dep] for dep in dep_frames])
            fallback = fallback.where(units.notna())
            unit_panels[field] = unit_panels[field].where(
                keep_reported, units.where(fallback.notna())
            )
        panels[field] = panels[field].where(keep_reported, fallback)

    def panel_for(field: str) -> pd.DataFrame:
        if field in panels:
            return panels[field]
        derived = _derived_field(schema, field)
        if derived is None:
            panels[field] = _empty_panel(calculation_index, symbol_list)
            return panels[field]
        deps = {
            _resolve_field_name(schema, dep): panel_for(
                _resolve_field_name(schema, dep)
            )
            for dep in _derived_dependencies(derived)
        }
        computed = _compute_derived(derived, deps)
        if _spec_get(derived, "require_matching_sec_units"):
            units = [unit_panels[dep] for dep in deps]
            lookback_days = _spec_get(derived, "lookback_days")
            if lookback_days:
                units += [
                    schema._lag_fundamental_days(unit, lookback_days) for unit in units
                ]
            computed = computed.where(_matching_sec_unit(units).notna())
        panels[field] = computed.reindex(index=calculation_index, columns=symbol_list)
        return panels[field]

    return {
        field: panel_for(field)
        .reindex(output_dates)
        .set_axis(target_index, axis="index")
        for field in requested_fields
    }


def _form_allowed(form: str, freq: str) -> bool:
    if freq == "annual":
        return form in _ANNUAL_FORMS
    if freq in {"quarterly", "ttm"}:
        return form in _QUARTERLY_FORMS
    return False


def _is_flow_concept_series(concepts: Iterable[str]) -> bool:
    return any(concept in _FLOW_CONCEPTS for concept in concepts)


def _to_ttm_flow_series(df: pd.DataFrame) -> pd.DataFrame:
    ttm = df.sort_values("period_end").copy()
    # Four rows are a trailing year only when they are four adjacent quarters;
    # a quarter missing from the facts would otherwise sum a 15-month window.
    window_days = (ttm["period_end"] - ttm["period_start"].shift(3)).dt.days
    valid_span = window_days.between(*ANNUAL_SPAN_DAYS)
    # Sum only consecutive runs of the same SEC unit. An otherwise eligible
    # window across a unit change or a blocked Q4 must still end the old TTM.
    unit_runs = ttm["_unit"].ne(ttm["_unit"].shift()).cumsum()
    mixed_units = unit_runs.ne(unit_runs.shift(3))
    unavailable_quarter = ttm["_unit_unavailable"].rolling(window=4).max().eq(1)
    ttm["_unit_unavailable"] = valid_span & (mixed_units | unavailable_quarter)
    ttm["value"] = (
        ttm.groupby(unit_runs, sort=False)["value"]
        .transform(lambda values: values.rolling(window=4).sum())
        .where(valid_span & ~ttm["_unit_unavailable"])
    )
    filed_values = list(ttm["filed"])
    ttm["filed"] = [
        pd.NaT if pos < 3 else max(filed_values[pos - 3 : pos + 1])
        for pos in range(len(filed_values))
    ]
    return ttm[ttm["filed"].notna() & (ttm["value"].notna() | ttm["_unit_unavailable"])]


def _target_index(
    start: str,
    end: str,
    index: pd.DatetimeIndex | None,
) -> pd.DatetimeIndex:
    if index is not None:
        return pd.DatetimeIndex(index)
    return pd.date_range(pd.Timestamp(start), pd.Timestamp(end), freq="D")


def _load_schema() -> Any:
    try:
        return importlib.import_module("backtest.loaders._fundamental_schema")
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "backtest.loaders._fundamental_schema is required for fundamentals loading"
        ) from exc


def _resolve_field_name(schema: Any, field: str) -> str:
    normalized = str(field).removeprefix("fund:")
    resolver = getattr(schema, "resolve_field", None)
    if not callable(resolver):
        return normalized
    resolved = resolver(normalized)
    if isinstance(resolved, str):
        return resolved.removeprefix("fund:")
    name = getattr(resolved, "name", None)
    if isinstance(name, str):
        return name.removeprefix("fund:")
    return normalized


def _collect_panel_requirements(
    schema: Any,
    fields: Iterable[str],
) -> tuple[set[str], set[int], bool]:
    """Collect raw inputs, cumulative day offsets and whether units are needed."""
    raw: set[str] = set()
    history_days: set[int] = set()
    visiting: set[str] = set()
    needs_units = False

    def visit(field: str) -> set[int]:
        nonlocal needs_units
        if field in visiting:
            raise ValueError(f"cyclic derived fundamental field: {field}")
        visiting.add(field)
        spec = _derived_field(schema, field)
        if spec is None:
            raw.add(field)
            spec = _raw_field_spec(schema, field)
        needs_units |= bool(_spec_get(spec, "require_matching_sec_units"))

        offsets = {0}
        for dep in _derived_dependencies(spec):
            offsets.update(visit(_resolve_field_name(schema, dep)))
        lookback_days = _spec_get(spec, "lookback_days")
        if lookback_days:
            offsets |= {days + lookback_days for days in offsets}
        visiting.remove(field)
        return offsets

    for field in fields:
        history_days.update(visit(field))
    history_days.discard(0)
    return raw, history_days, needs_units


def _derived_field(schema: Any, field: str) -> Any | None:
    return getattr(schema, "DERIVED_FIELDS", {}).get(field)


def _raw_field_spec(schema: Any, field: str) -> Any | None:
    raw_fields = getattr(schema, "RAW_FIELDS", {})
    if isinstance(raw_fields, dict):
        return raw_fields.get(field)
    return getattr(raw_fields, field, None)


def _spec_get(derived: Any, key: str) -> Any:
    """Read a derived-field spec entry from either a mapping or an object."""
    if isinstance(derived, dict):
        return derived.get(key)
    return getattr(derived, key, None)


def _derived_dependencies(derived: Any) -> list[str]:
    deps = _spec_get(derived, "dependencies") or ()
    return [str(dep) for dep in deps]


def _compute_derived(derived: Any, dependencies: dict[str, pd.DataFrame]) -> pd.DataFrame:
    compute = _spec_get(derived, "compute")
    if not callable(compute):
        raise ValueError(f"derived field has no callable compute: {derived!r}")
    try:
        result = compute(dependencies)
    except TypeError:
        result = compute(**dependencies)
    if not isinstance(result, pd.DataFrame):
        result = pd.DataFrame(result)
    return result


def _matching_sec_unit(dependencies: list[pd.DataFrame]) -> pd.DataFrame:
    """Keep the shared monetary label where all required units agree."""
    common_unit = dependencies[0]
    for units in dependencies[1:]:
        common_unit = common_unit.where(common_unit.eq(units).fillna(False))
    return common_unit


def _resolve_ciks(symbols: list[str]) -> dict[str, str | None]:
    """Map each symbol to its SEC CIK.

    Args:
        symbols: Requested symbols.

    Returns:
        A symbol -> CIK mapping; the value is ``None`` for a symbol the SEC
        ticker table does not carry.

    Raises:
        ValueError: If no symbol resolves. Returning an all-null panel here
            reads as "this issuer reports nothing" rather than "this loader
            cannot serve this market", which is the more damaging of the two.
    """
    ciks: dict[str, str | None] = {}
    missing: list[str] = []
    for symbol in symbols:
        cik = sec_edgar_client.cik_for(symbol)
        ciks[symbol] = cik
        if cik is None:
            missing.append(symbol)
    if missing:
        logger.warning("No SEC CIK for symbols: %s", ", ".join(missing))
    if symbols and len(missing) == len(symbols):
        raise ValueError(
            f"no SEC CIK resolved for any of: {', '.join(missing)}. The "
            "fundamentals loader is US-only (SEC XBRL); pass a US ticker with "
            "or without a .US suffix, e.g. 'AAPL' or 'AAPL.US'."
        )
    return ciks


def _load_symbol_raw_frame(
    *,
    symbol: str,
    cik: str | None,
    raw_fields: list[str],
    schema: Any,
    start: str,
    end: str,
    freq: str,
    pit: bool,
    index: pd.DatetimeIndex,
    cache_timeframe: str,
    include_units: bool,
) -> pd.DataFrame:
    if cik is None:
        return _empty_field_frame(index, raw_fields)

    def fetch() -> pd.DataFrame:
        return _fetch_symbol_raw_frame(
            symbol=symbol,
            cik=cik,
            raw_fields=raw_fields,
            schema=schema,
            freq=freq,
            pit=pit,
            index=index,
            include_units=include_units,
        )

    cache_source = (
        "sec_fundamentals_unit_guard_v1" if freq != "annual" else "sec_fundamentals"
    )
    if pit and freq != "annual":
        cache_source = "sec_fundamentals_unit_guard_q4_pit_v1"
    cached = cached_loader_fetch(
        source=cache_source,
        symbol=symbol,
        timeframe=cache_timeframe,
        start_date=start,
        end_date=end,
        fields=raw_fields,
        fetch=fetch,
        source_revision=(
            "sec-diluted-shares-span-v1" if "shares_diluted" in raw_fields else None
        ),
    )
    if cached is None:
        return _empty_field_frame(index, raw_fields)
    companion_columns = [
        column
        for column in cached
        if column.startswith((_UNIT_COLUMN_PREFIX, _UNAVAILABLE_COLUMN_PREFIX))
    ]
    return cached.reindex(index=index, columns=raw_fields + companion_columns)


def _fetch_symbol_raw_frame(
    *,
    symbol: str,
    cik: str,
    raw_fields: list[str],
    schema: Any,
    freq: str,
    pit: bool,
    index: pd.DatetimeIndex,
    include_units: bool,
) -> pd.DataFrame:
    frame = _empty_field_frame(index, raw_fields)
    if include_units:
        unit_columns = [_UNIT_COLUMN_PREFIX + field for field in raw_fields]
        frame = frame.reindex(columns=raw_fields + unit_columns)
    try:
        facts = sec_edgar_client.get_company_facts(cik)
    except Exception as exc:  # noqa: BLE001 - one bad symbol should not abort the panel
        logger.warning("SEC companyfacts failed for %s: %s", symbol, exc)
        return frame

    concept_map = getattr(schema, "SEC_CONCEPT_MAP", {})
    for field in raw_fields:
        concepts = list(concept_map.get(field, ()))
        if not concepts:
            logger.warning("SEC concept miss for %s field %s: no aliases configured", symbol, field)
            continue
        sparse = _extract_concept_series(
            facts,
            concepts,
            freq,
            pit=pit,
            nonadditive_duration=field == "shares_diluted",
        )
        if sparse.empty:
            logger.warning(
                "SEC concept miss for %s field %s: aliases=%s",
                symbol,
                field,
                ",".join(concepts),
            )
            continue
        aligned = _ffill_pit(sparse, index)
        frame[field] = aligned["value"]
        if include_units:
            units = aligned["_unit"].astype("string")
            # Compare declared currency labels, excluding no-currency and test codes.
            monetary = units.str.fullmatch("[A-Z]{3}", na=False) & ~units.isin(
                {"XXX", "XTS"}
            )
            frame[_UNIT_COLUMN_PREFIX + field] = units.where(
                monetary & aligned["value"].notna()
            )
        unavailable = aligned["_unit_unavailable"].eq(True)
        if unavailable.any() and callable(
            _spec_get(_raw_field_spec(schema, field), "compute")
        ):
            frame[_UNAVAILABLE_COLUMN_PREFIX + field] = unavailable
    return frame


def _empty_field_frame(index: pd.DatetimeIndex, fields: list[str]) -> pd.DataFrame:
    return pd.DataFrame(index=index, columns=fields, dtype="float64")


def _empty_panel(index: pd.DatetimeIndex, symbols: list[str]) -> pd.DataFrame:
    return pd.DataFrame(index=index, columns=symbols, dtype="float64")
