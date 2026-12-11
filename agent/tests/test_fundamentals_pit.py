from __future__ import annotations

import json
import sys
from pathlib import Path
from types import ModuleType

import pandas as pd
import pytest

from backtest.loaders import base, fundamentals_loader


def _install_schema_stub(monkeypatch: pytest.MonkeyPatch) -> None:
    schema = ModuleType("backtest.loaders._fundamental_schema")
    schema.SEC_CONCEPT_MAP = {
        "revenue": [
            "RevenueFromContractWithCustomerExcludingAssessedTax",
            "Revenues",
        ],
        "net_income": ["NetIncomeLoss"],
    }
    schema.DERIVED_FIELDS = {}
    schema.resolve_field = lambda field: field.removeprefix("fund:")
    monkeypatch.setitem(sys.modules, "backtest.loaders._fundamental_schema", schema)


def _facts(concept_rows: dict[str, list[dict[str, object]]]) -> dict[str, object]:
    return {
        "facts": {
            "us-gaap": {
                concept: {"units": {"USD": rows}}
                for concept, rows in concept_rows.items()
            }
        }
    }


def _fact_row(
    end: str,
    filed: str,
    value: float,
    *,
    form: str = "10-Q",
    start: str | None = None,
) -> dict[str, object]:
    if start is None:
        # Default to a true-quarter duration so flow-concept frames survive
        # the loader's start/end span filter.
        start = (pd.Timestamp(end) - pd.Timedelta(days=91)).strftime("%Y-%m-%d")
    return {"start": start, "end": end, "filed": filed, "val": value, "form": form}


def _patch_sec(
    monkeypatch: pytest.MonkeyPatch,
    facts_by_symbol: dict[str, dict[str, object]],
) -> None:
    def cik_for(symbol: str) -> str | None:
        return f"CIK-{symbol}" if symbol in facts_by_symbol else None

    def get_company_facts(cik: str) -> dict[str, object]:
        symbol = cik.removeprefix("CIK-")
        return facts_by_symbol[symbol]

    monkeypatch.setattr(fundamentals_loader.sec_edgar_client, "cik_for", cik_for)
    monkeypatch.setattr(
        fundamentals_loader.sec_edgar_client,
        "get_company_facts",
        get_company_facts,
    )


def test_filed_at_t_plus_30_does_not_appear_before_filed_date(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_schema_stub(monkeypatch)
    _patch_sec(
        monkeypatch,
        {
            "AAA": _facts(
                {
                    "Revenues": [
                        _fact_row("2023-12-31", "2024-01-30", 100.0),
                    ]
                }
            )
        },
    )
    index = pd.date_range("2024-01-01", "2024-02-05", freq="D")

    panel = fundamentals_loader.load_fundamental_panel(
        ["AAA"],
        ["revenue"],
        "2024-01-01",
        "2024-02-05",
        freq="quarterly",
        index=index,
    )

    revenue = panel["revenue"]["AAA"]
    assert pd.isna(revenue.loc["2024-01-29"])
    assert revenue.loc["2024-01-30"] == 100.0
    assert revenue.loc["2024-02-05"] == 100.0


def test_restatement_first_filed_is_pit_and_latest_filed_is_research_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_schema_stub(monkeypatch)
    _patch_sec(
        monkeypatch,
        {
            "AAA": _facts(
                {
                    "Revenues": [
                        _fact_row("2023-12-31", "2024-01-15", 100.0),
                        _fact_row("2023-12-31", "2024-07-15", 120.0),
                    ]
                }
            )
        },
    )
    index = pd.date_range("2024-01-10", "2024-07-20", freq="D")

    pit_panel = fundamentals_loader.load_fundamental_panel(
        ["AAA"],
        ["revenue"],
        "2024-01-10",
        "2024-07-20",
        freq="quarterly",
        pit=True,
        index=index,
    )
    research_panel = fundamentals_loader.load_fundamental_panel(
        ["AAA"],
        ["revenue"],
        "2024-01-10",
        "2024-07-20",
        freq="quarterly",
        pit=False,
        index=index,
    )

    assert pit_panel["revenue"].loc["2024-07-20", "AAA"] == 100.0
    assert research_panel["revenue"].loc["2024-07-14", "AAA"] != 120.0
    assert research_panel["revenue"].loc["2024-07-15", "AAA"] == 120.0


def test_ffill_anchors_on_filed_date_not_period_end(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_schema_stub(monkeypatch)
    _patch_sec(
        monkeypatch,
        {
            "AAA": _facts(
                {
                    "Revenues": [
                        _fact_row("2024-03-31", "2024-05-01", 77.0),
                    ]
                }
            )
        },
    )
    index = pd.to_datetime(["2024-04-15", "2024-05-01"])

    panel = fundamentals_loader.load_fundamental_panel(
        ["AAA"],
        ["revenue"],
        "2024-04-15",
        "2024-05-01",
        freq="quarterly",
        index=index,
    )

    assert pd.isna(panel["revenue"].loc[pd.Timestamp("2024-04-15"), "AAA"])
    assert panel["revenue"].loc[pd.Timestamp("2024-05-01"), "AAA"] == 77.0


def test_concept_alias_union_resolves_new_standard_revenue_concept(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_schema_stub(monkeypatch)
    _patch_sec(
        monkeypatch,
        {
            "AAA": _facts(
                {
                    "RevenueFromContractWithCustomerExcludingAssessedTax": [
                        _fact_row("2024-03-31", "2024-04-25", 150.0),
                    ]
                }
            )
        },
    )
    index = pd.to_datetime(["2024-04-24", "2024-04-25"])

    panel = fundamentals_loader.load_fundamental_panel(
        ["AAA"],
        ["revenue"],
        "2024-04-24",
        "2024-04-25",
        freq="quarterly",
        index=index,
    )

    assert pd.isna(panel["revenue"].loc[pd.Timestamp("2024-04-24"), "AAA"])
    assert panel["revenue"].loc[pd.Timestamp("2024-04-25"), "AAA"] == 150.0


def test_panel_shape_aligns_to_given_index_and_missing_cik_is_nan(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _install_schema_stub(monkeypatch)
    _patch_sec(
        monkeypatch,
        {
            "AAA": _facts(
                {
                    "Revenues": [
                        _fact_row("2024-03-31", "2024-04-25", 150.0),
                    ]
                }
            )
        },
    )
    index = pd.to_datetime(["2024-04-20", "2024-04-25", "2024-04-30"])

    panel = fundamentals_loader.load_fundamental_panel(
        ["AAA", "MISS"],
        ["revenue"],
        "2024-04-01",
        "2024-04-30",
        freq="quarterly",
        index=index,
    )

    frame = panel["revenue"]
    assert frame.shape == (3, 2)
    assert list(frame.index) == list(index)
    assert list(frame.columns) == ["AAA", "MISS"]
    assert frame.loc[pd.Timestamp("2024-04-25"), "AAA"] == 150.0
    assert frame["MISS"].isna().all()
    assert "No SEC CIK for symbols: MISS" in caplog.text


def test_ttm_flow_fields_use_four_quarter_rolling_sum_on_latest_filed_date(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_schema_stub(monkeypatch)
    _patch_sec(
        monkeypatch,
        {
            "AAA": _facts(
                {
                    "Revenues": [
                        _fact_row("2023-03-31", "2023-04-25", 10.0),
                        _fact_row("2023-06-30", "2023-07-25", 20.0),
                        _fact_row("2023-09-30", "2023-10-25", 30.0),
                        _fact_row("2023-12-31", "2024-01-25", 40.0),
                    ]
                }
            )
        },
    )
    index = pd.to_datetime(["2024-01-24", "2024-01-25", "2024-01-26"])

    panel = fundamentals_loader.load_fundamental_panel(
        ["AAA"],
        ["revenue"],
        "2024-01-24",
        "2024-01-26",
        index=index,
    )

    assert pd.isna(panel["revenue"].loc[pd.Timestamp("2024-01-24"), "AAA"])
    assert panel["revenue"].loc[pd.Timestamp("2024-01-25"), "AAA"] == 100.0
    assert panel["revenue"].loc[pd.Timestamp("2024-01-26"), "AAA"] == 100.0


def test_ytd_and_full_year_frames_are_excluded_and_q4_is_synthesized(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression: SEC duration entries mix 3-month, YTD, and full-year frames.

    Live AAPL data produced a ~$1T "TTM revenue" because YTD frames sharing a
    quarter's end date were rolled into the four-quarter sum. Only true-quarter
    spans may enter the rolling sum, and the fiscal Q4 (reported only inside
    the 10-K full-year frame) must be synthesized as FY - (Q1 + Q2 + Q3),
    anchored on the 10-K filed date.
    """
    _install_schema_stub(monkeypatch)
    _patch_sec(
        monkeypatch,
        {
            "AAPL": _facts(
                {
                    "Revenues": [
                        # FY2023: three true quarters filed via 10-Qs...
                        _fact_row("2023-03-31", "2023-04-20", 10.0, start="2023-01-01"),
                        _fact_row("2023-06-30", "2023-07-20", 20.0, start="2023-04-01"),
                        # ...plus a YTD frame sharing the Q2 end date (must be ignored)
                        _fact_row("2023-06-30", "2023-07-20", 30.0, start="2023-01-01"),
                        _fact_row("2023-09-30", "2023-10-20", 30.0, start="2023-07-01"),
                        # 10-K: full-year frame only (no explicit Q4) => Q4 = 100-60 = 40
                        _fact_row("2023-12-31", "2024-02-01", 100.0, form="10-K", start="2023-01-01"),
                    ]
                }
            )
        },
    )
    index = pd.to_datetime(["2024-01-31", "2024-02-01", "2024-02-02"])
    panel = fundamentals_loader.load_fundamental_panel(
        ["AAPL"],
        ["revenue"],
        "2024-01-31",
        "2024-02-02",
        freq="ttm",
        pit=True,
        source="sec",
        index=index,
    )
    series = panel["revenue"]["AAPL"]
    # Before the 10-K filing there is no complete four-quarter window.
    assert pd.isna(series.loc[pd.Timestamp("2024-01-31")])
    # From the 10-K filed date: TTM = 10 + 20 + 30 + synthesized Q4 (40) = 100,
    # NOT values inflated by the 30.0 YTD frame or the 100.0 full-year frame.
    assert series.loc[pd.Timestamp("2024-02-01")] == 100.0
    assert series.loc[pd.Timestamp("2024-02-02")] == 100.0


def test_unresolvable_symbols_fail_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    """A market this loader cannot serve must raise, not return an empty panel.

    ``get_fundamentals("600519.SH")`` used to answer ``ok: true`` with every
    value null, which reads as "this issuer reports nothing" rather than "this
    loader is US-only".
    """
    _install_schema_stub(monkeypatch)
    _patch_sec(monkeypatch, {})

    with pytest.raises(ValueError, match="no SEC CIK resolved"):
        fundamentals_loader.load_fundamental_panel(
            symbols=["600519.SH"],
            fields=["revenue"],
            start="2023-01-01",
            end="2023-03-01",
        )


def test_a_partially_resolvable_batch_still_loads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One unresolvable symbol must not sink the symbols that do resolve."""
    _install_schema_stub(monkeypatch)
    _patch_sec(
        monkeypatch,
        {"AAPL": _facts({"Revenues": [_fact_row("2023-12-31", "2024-01-30", 100.0)]})},
    )

    panel = fundamentals_loader.load_fundamental_panel(
        ["AAPL", "600519.SH"],
        ["revenue"],
        "2024-01-01",
        "2024-02-05",
        freq="quarterly",
    )
    assert panel["revenue"]["AAPL"].notna().any()
    assert panel["revenue"]["600519.SH"].isna().all()


@pytest.mark.parametrize(
    ("use_trading_index", "warm_cache"),
    [
        pytest.param(False, False, id="calendar"),
        pytest.param(True, False, id="trading-index"),
        pytest.param(True, True, id="raw-cache"),
    ],
)
def test_growth_uses_filed_history_outside_output_window(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    use_trading_index: bool,
    warm_cache: bool,
) -> None:
    filings = [
        ("2022", "2023-02-15"),
        ("2023", "2024-02-21"),
        ("2024", "2025-02-19"),
    ]
    _patch_sec(
        monkeypatch,
        {
            "AAA": _facts(
                {
                    concept: [
                        _fact_row(
                            f"{year}-12-31",
                            filed,
                            value,
                            form="10-K",
                            start=f"{year}-01-01",
                        )
                        for (year, filed), value in zip(filings, values, strict=True)
                    ]
                    for concept, values in {
                        "Assets": [100.0, 120.0, 150.0],
                        "Revenues": [60.0, 80.0, 100.0],
                        "NetIncomeLoss": [-15.0, -10.0, 5.0],
                    }.items()
                }
            )
        },
    )
    start, end = "2025-02-18", "2025-02-21"
    dates = pd.date_range(start, end, freq="D")
    target_index = dates.delete(2).rename("trade_date") if use_trading_index else dates
    # The leap day makes 2025-02-20 minus 365 days equal the 2024-02-21
    # filing date. The newer filing becomes the denominator on 2025-02-20.
    expected_values = {
        "asset_growth": [0.2, 0.5, 0.25, 0.25],
        "revenue_growth": [1 / 3, 2 / 3, 0.25, 0.25],
        "earnings_growth": [1 / 3, 4 / 3, 1.5, 1.5],
        "total_assets": [120.0, 150.0, 150.0, 150.0],
    }

    monkeypatch.setattr(base, "loader_cache_enabled", lambda: warm_cache)
    monkeypatch.setattr(base, "loader_cache_root", lambda: tmp_path)
    if warm_cache:
        raw_fields = ["net_income", "revenue", "total_assets"]
        zoned_index = target_index.tz_localize("America/New_York")
        base.loader_cache_put(
            source="sec_fundamentals",
            symbol="AAA",
            timeframe="annual:pit=1",
            start_date=start,
            end_date=end,
            fields=raw_fields,
            frame=pd.DataFrame(900.0, index=zoned_index, columns=raw_fields),
        )
        raw = fundamentals_loader.load_fundamental_panel(
            ["AAA"],
            raw_fields,
            start,
            end,
            freq="annual",
            index=zoned_index,
        )
        assert raw["total_assets"]["AAA"].tolist() == [120.0, 150.0, 150.0]
        assert raw["total_assets"].index.identical(zoned_index)
        assert len(list(tmp_path.rglob("*.parquet"))) == 2

    wide = fundamentals_loader.load_fundamental_panel(
        ["AAA"],
        list(expected_values),
        "2024-02-16",
        end,
        freq="annual",
    )
    narrow = fundamentals_loader.load_fundamental_panel(
        ["AAA"],
        list(expected_values),
        start,
        end,
        freq="annual",
        index=target_index if use_trading_index else None,
    )

    for field, values in expected_values.items():
        expected = pd.DataFrame({"AAA": values}, index=dates).reindex(target_index)
        pd.testing.assert_frame_equal(wide[field].reindex(target_index), expected)
        pd.testing.assert_frame_equal(narrow[field], expected)

    if not use_trading_index:
        from src.tools.get_fundamentals_tool import GetFundamentalsTool

        response = json.loads(
            GetFundamentalsTool().execute(
                symbols=["AAA"],
                fields=list(expected_values),
                start=start,
                end=end,
                freq="annual",
            )
        )
        assert response["ok"] is True
        for field, values in expected_values.items():
            rows = response["data"][field]
            assert [row["date"] for row in rows] == [date.isoformat() for date in dates]
            assert [row["AAA"] for row in rows] == pytest.approx(values)

    if warm_cache:
        # Same bounds and fields, but one additional evaluation date changes
        # the required historical sample as well as the returned rows.
        alternate = fundamentals_loader.load_fundamental_panel(
            ["AAA"],
            list(expected_values),
            start,
            end,
            freq="annual",
            index=dates,
        )
        for field, values in expected_values.items():
            pd.testing.assert_frame_equal(
                alternate[field], pd.DataFrame({"AAA": values}, index=dates)
            )


@pytest.mark.parametrize("entry", ["loader", "runner"])
def test_filing_alignment_uses_local_dates_and_preserves_price_index(
    monkeypatch: pytest.MonkeyPatch, entry: str
) -> None:
    _patch_sec(
        monkeypatch,
        {
            "AAA": _facts(
                {
                    "Assets": [
                        _fact_row("2022-12-31", "2023-02-15", 100.0, form="10-K"),
                        _fact_row("2023-12-31", "2024-02-21", 120.0, form="10-K"),
                        _fact_row("2024-12-31", "2025-02-19", 150.0, form="10-K"),
                        _fact_row("2025-12-31", "2026-02-18", 900.0, form="10-K"),
                    ]
                }
            )
        },
    )
    monkeypatch.setattr(base, "loader_cache_enabled", lambda: False)
    prices = (
        pd.to_datetime(
            [
                "2025-02-19 00:00",
                "2025-02-18 23:00",
                "2025-02-19 14:30",
                "2025-02-19 00:00",
                "2025-02-20 23:00",
            ]
        )
        .tz_localize("America/New_York")
        .rename("price_time")
    )
    fields = ["total_assets", "asset_growth"]
    start, end = "2025-02-18", "2025-02-20"
    if entry == "loader":
        result = fundamentals_loader.load_fundamental_panel(
            ["AAA"],
            fields,
            start,
            end,
            freq="annual",
            index=prices,
        )
    else:
        from backtest.runner import _inject_fundamental_panel

        panel = _inject_fundamental_panel(
            {"close": pd.DataFrame(100.0, index=prices, columns=["AAA"])},
            symbols=["AAA"],
            fund_columns=[f"fund:{field}" for field in fields],
            start=start,
            end=end,
            freq="annual",
        )
        result = {field: panel[f"fund:{field}"] for field in fields}

    assert result["total_assets"].index.identical(prices)
    assert result["asset_growth"].index.identical(prices)
    assert result["total_assets"]["AAA"].tolist() == [150.0, 120.0, 150.0, 150.0, 150.0]
    assert result["asset_growth"]["AAA"].tolist() == pytest.approx(
        [0.5, 0.2, 0.5, 0.5, 0.25]
    )


def test_growth_lag_uses_calendar_day_across_dst(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_sec(
        monkeypatch,
        {
            "AAA": _facts(
                {
                    "Assets": [
                        _fact_row("2022-12-31", "2023-02-15", 100.0, form="10-K"),
                        _fact_row("2023-12-31", "2024-03-10", 120.0, form="10-K"),
                        _fact_row("2024-12-31", "2025-02-19", 150.0, form="10-K"),
                    ]
                }
            )
        },
    )
    monkeypatch.setattr(base, "loader_cache_enabled", lambda: False)
    start, end = "2025-03-09", "2025-03-10"
    dates = pd.date_range(start, end, tz="America/New_York", name="trade_date")
    # At New York midnight after the DST change, the elapsed-time shift lands
    # on 2024-03-09 23:00. The daily filing cutoff belongs to 2024-03-10.
    assert dates[-1] - pd.Timedelta(days=365) == pd.Timestamp(
        "2024-03-09 23:00", tz="America/New_York"
    )
    result = fundamentals_loader.load_fundamental_panel(
        ["AAA"],
        ["asset_growth"],
        start,
        end,
        freq="annual",
        index=dates,
    )["asset_growth"]
    assert result.index.identical(dates)
    assert result["AAA"].tolist() == pytest.approx([0.5, 0.25])
