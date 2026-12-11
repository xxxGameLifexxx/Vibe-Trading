"""Basic shares cannot silently fill a missing diluted-share observation."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from backtest.loaders import base, fundamentals_loader


def _facts(concept_rows: dict[str, list[dict[str, object]]]) -> dict[str, object]:
    return {
        "facts": {
            "us-gaap": {
                concept: {"units": {"shares": rows}}
                for concept, rows in concept_rows.items()
            }
        }
    }


def _share_row(
    end: str, filed: str, value: float, *, form: str = "10-Q", start: str | None = None
) -> dict[str, object]:
    if start is None:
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


def _load_shares(
    monkeypatch: pytest.MonkeyPatch,
    facts: dict[str, object],
    start: str = "2017-05-01",
    end: str = "2017-05-10",
    *,
    freq: str = "quarterly",
) -> pd.Series:
    _patch_sec(monkeypatch, {"AAA": facts})
    index = pd.date_range(start, end, freq="D")
    panel = fundamentals_loader.load_fundamental_panel(
        ["AAA"],
        ["shares_diluted"],
        start,
        end,
        freq=freq,
        index=index,
    )
    return panel["shares_diluted"]["AAA"]


def test_basic_count_does_not_fill_missing_diluted_shares(monkeypatch):
    facts = _facts({"WeightedAverageNumberOfSharesOutstandingBasic": [
        _share_row("2017-03-31", "2017-05-03", 1000.0)
    ]})
    # Even equal rounded EPS is not proof that share counts are identical.
    facts["facts"]["us-gaap"].update({
        name: {"units": {"USD/shares": [_share_row("2017-03-31", "2017-05-03", 1.0)]}}
        for name in ("EarningsPerShareBasic", "EarningsPerShareDiluted")
    })
    assert _load_shares(monkeypatch, facts).isna().all()


def test_diluted_concept_wins_over_basic_from_the_same_filing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    facts = _facts(
        {
            "WeightedAverageNumberOfDilutedSharesOutstanding": [
                _share_row("2017-03-31", "2017-05-03", 1000.0)
            ],
            "WeightedAverageNumberOfSharesOutstandingBasic": [
                _share_row("2017-03-31", "2017-05-03", 990.0)
            ],
        }
    )

    shares = _load_shares(monkeypatch, facts)

    assert shares.loc["2017-05-10"] == 1000.0


def test_diluted_shares_only_appear_on_their_own_filing_date(monkeypatch):
    facts = _facts(
        {
            "WeightedAverageNumberOfSharesOutstandingBasic": [
                _share_row("2017-03-31", "2017-05-03", 990.0)
            ],
            "WeightedAverageNumberOfDilutedSharesOutstanding": [
                _share_row("2017-03-31", "2017-08-03", 1000.0)
            ],
        }
    )

    shares = _load_shares(monkeypatch, facts, "2017-05-01", "2017-08-10")

    assert pd.isna(shares.loc["2017-05-03"])
    assert pd.isna(shares.loc["2017-08-02"])
    assert shares.loc["2017-08-03"] == 1000.0
    assert shares.loc["2017-08-10"] == 1000.0


def test_no_share_concept_at_all_stays_nan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    facts = _facts({"Assets": [_share_row("2017-03-31", "2017-05-03", 1000.0)]})

    shares = _load_shares(monkeypatch, facts)

    assert shares.isna().all()


_DILUTED_CONCEPT = "WeightedAverageNumberOfDilutedSharesOutstanding"
_MILLION = 1_000_000
_FY_FILED = "2024-02-27"


@pytest.fixture
def reported_share_spans() -> list[dict[str, object]]:
    return [
        _share_row("2023-03-31", "2023-04-28", 1000 * _MILLION, start="2023-01-01"),
        _share_row("2023-06-30", "2023-08-04", 950 * _MILLION, start="2023-01-01"),
        _share_row("2023-06-30", "2023-08-04", 900 * _MILLION, start="2023-04-01"),
        _share_row("2023-09-30", "2023-11-03", 900 * _MILLION, start="2023-01-01"),
        _share_row("2023-09-30", "2023-11-03", 800 * _MILLION, start="2023-07-01"),
        _share_row(
            "2023-12-31", _FY_FILED, 850 * _MILLION, start="2023-01-01", form="10-K"
        ),
        _share_row(
            "2023-12-31", _FY_FILED, 700 * _MILLION, start="2023-10-01", form="10-K"
        ),
    ]


@pytest.mark.parametrize("freq", ["quarterly", "ttm"])
@pytest.mark.parametrize("reported_q4", [False, True])
def test_diluted_shares_select_reported_quarter_span(
    monkeypatch: pytest.MonkeyPatch,
    reported_share_spans: list[dict[str, object]],
    freq: str,
    reported_q4: bool,
) -> None:
    rows = reported_share_spans if reported_q4 else reported_share_spans[:-1]
    shares = _load_shares(
        monkeypatch,
        _facts({_DILUTED_CONCEPT: rows}),
        "2023-08-03",
        _FY_FILED,
        freq=freq,
    )

    actual = shares.loc[["2023-08-03", "2023-08-04", "2024-02-26", _FY_FILED]]
    assert (actual / _MILLION).tolist() == [1000, 900, 800, 700 if reported_q4 else 800]


def test_annual_diluted_shares_require_full_year_span(
    monkeypatch: pytest.MonkeyPatch,
    reported_share_spans: list[dict[str, object]],
) -> None:
    # The 10-K can place its explicit fourth quarter before its annual count.
    facts = _facts({_DILUTED_CONCEPT: reported_share_spans[::-1]})
    shares = _load_shares(monkeypatch, facts, "2024-02-26", _FY_FILED, freq="annual")
    assert pd.isna(shares.iloc[0])
    assert shares.iloc[1] == 850 * _MILLION


def test_tool_reports_actual_share_units_for_default_ttm(
    monkeypatch: pytest.MonkeyPatch,
    reported_share_spans: list[dict[str, object]],
) -> None:
    from src.tools.get_fundamentals_tool import GetFundamentalsTool

    _patch_sec(monkeypatch, {"AAA": _facts({_DILUTED_CONCEPT: reported_share_spans})})
    response = json.loads(
        GetFundamentalsTool().execute(
            symbols=["AAA"],
            fields=["shares_diluted"],
            start="2024-02-26",
            end=_FY_FILED,
        )
    )
    assert response["ok"] is True
    assert response["freq"] == "ttm"
    assert response["data"]["shares_diluted"] == [
        {"date": "2024-02-26T00:00:00", "AAA": 800 * _MILLION},
        {"date": "2024-02-27T00:00:00", "AAA": 700 * _MILLION},
    ]


def test_old_diluted_share_cache_is_rebuilt(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    reported_share_spans: list[dict[str, object]],
) -> None:
    monkeypatch.setattr(base, "loader_cache_enabled", lambda: True)
    monkeypatch.setattr(base, "loader_cache_root", lambda: tmp_path)
    start, freq = "2024-02-26", "ttm"
    dates = pd.date_range(start, _FY_FILED)
    base.loader_cache_put(
        source="sec_fundamentals",
        symbol="AAA",
        timeframe=f"{freq}:pit=1",
        start_date=start,
        end_date=_FY_FILED,
        fields=["shares_diluted"],
        frame=pd.DataFrame(
            {"shares_diluted": [900 * _MILLION, 850 * _MILLION]}, index=dates
        ),
    )
    assert len(list(tmp_path.rglob("*.parquet"))) == 1

    facts = _facts({_DILUTED_CONCEPT: reported_share_spans})
    shares = _load_shares(monkeypatch, facts, start, _FY_FILED, freq=freq)
    assert (shares / _MILLION).tolist() == [800, 700]

    def unexpected_fetch(cik: str) -> dict[str, object]:
        pytest.fail("unchanged inputs should now use the corrected cache")

    monkeypatch.setattr(
        fundamentals_loader.sec_edgar_client, "get_company_facts", unexpected_fetch
    )
    cached = fundamentals_loader.load_fundamental_panel(
        ["AAA"],
        ["shares_diluted"],
        start,
        _FY_FILED,
        freq=freq,
        index=dates,
    )["shares_diluted"]["AAA"]
    pd.testing.assert_series_equal(cached, shares)
