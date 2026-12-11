"""Saved market data keeps its sampling provenance through calculations."""

from __future__ import annotations

import csv
import json
from collections.abc import Callable
from pathlib import Path

import pytest

from backtest.loaders import local_loader
from src.tools.market_data_tool import MarketDataTool
from src.tools.path_utils import FileRoots
from src.tools.quantlib_tool import QuantlibCallTool


@pytest.fixture
def tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Callable[[int], dict], Callable[..., dict]]:
    closes = [100, 60, 100, 90, 100]
    prices = tmp_path / "prices.csv"
    prices.write_text(
        "date,open,high,low,close,volume\n"
        + "".join(
            f"2026-11-{day},{close},{close},{close},{close},10\n"
            for day, close in enumerate(closes, start=16)
        ),
        encoding="utf-8",
    )
    config = tmp_path / "config.yaml"
    config.write_text(
        json.dumps(
            {"sources": [{"symbol": "AAPL.US", "type": "csv", "path": str(prices)}]}
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(local_loader, "_CONFIG_PATH", config)
    monkeypatch.setenv("VIBE_TRADING_HOME", str(tmp_path / "runtime"))
    monkeypatch.setenv("VIBE_GATEWAY_CACHE_DIR", str(tmp_path / "gateway-cache"))

    root = tmp_path / "workspace"
    root.mkdir()
    file_roots = FileRoots(
        reads="",
        writes="",
        runs=str(root),
        runtime_root=tmp_path,
        swarm_runs_root=tmp_path,
        home=tmp_path,
        cwd=tmp_path,
    )
    market = MarketDataTool(roots=file_roots)
    quantlib = QuantlibCallTool(roots=file_roots)

    def fetch(max_rows: int) -> dict:
        return json.loads(
            market.execute(
                source="local",
                codes=["AAPL.US"],
                start_date="2026-11-16",
                end_date="2026-11-20",
                run_dir=str(root),
                max_rows=max_rows,
            )
        )

    def calculate(module: str, function: str, **kwargs: object) -> dict:
        return json.loads(
            quantlib.execute(
                action="call",
                module=module,
                function=function,
                kwargs=kwargs,
                run_dir=str(root),
            )
        )

    return fetch, calculate


def _close_ref(receipt: dict, artifact_key: str, **selection: str) -> dict:
    artifact = receipt[artifact_key]
    ref = {
        "path": artifact["path"],
        "sha256": artifact["sha256"],
        "column": "close",
        "index": "trade_date",
        **selection,
    }
    if artifact_key == "_result_file":
        ref["pointer"] = "/AAPL.US"
    return {"__data_ref__": ref}


def test_generated_sampled_csv_refuses_consecutive_returns(tools) -> None:
    fetch, calculate = tools
    receipt = fetch(3)
    assert receipt["AAPL.US"]["truncated"] is True
    assert [row["close"] for row in receipt["AAPL.US"]["data"]] == [100, 100, 100]
    assert receipt["_csv_file"]["sampled"] is True
    with Path(receipt["_csv_file"]["path"]).open(encoding="utf-8", newline="") as file:
        assert {row["sampled"] for row in csv.DictReader(file)} == {"True"}

    for artifact_key in ("_result_file", "_csv_file"):
        returns = _close_ref(receipt, artifact_key, transform="pct_change")
        result = calculate("risk", "historical_var", returns=returns)
        assert result["ok"] is False, result
        assert "Sampled rows cannot produce consecutive-bar returns" in result["error"]


@pytest.mark.parametrize("artifact_key", ["_csv_file", "_result_file"])
def test_generated_complete_bars_return_correct_daily_var(
    tools, artifact_key: str
) -> None:
    fetch, calculate = tools
    receipt = fetch(0)
    assert receipt["_csv_file"]["sampled"] is False
    returns = _close_ref(receipt, artifact_key, transform="pct_change")
    result = calculate("risk", "historical_var", returns=returns)
    assert result["ok"] is True, result
    assert result["result"] == pytest.approx(0.4)
    assert result["input_sources"][0]["sampled"] is False
    assert result["input_sources"][0]["output_rows"] == 4


def test_last_sampled_quote_keeps_its_basis_when_used_for_pricing(tools) -> None:
    fetch, calculate = tools
    spot = _close_ref(fetch(3), "_csv_file", select="last")
    result = calculate("options", "bs_price", S=spot, K=90, T=0, r=0.05, sigma=0.2)

    assert result["ok"] is True, result
    assert result["result"] == pytest.approx(10.0)
    [source] = result["input_sources"]
    assert source["sampled"] is True
    assert source["input_rows"] == 3
    assert source["select"] == "last"
    assert source["selected_index"].startswith("2026-11-20")


def test_plain_csv_prices_support_consecutive_returns(tools, tmp_path: Path) -> None:
    _, calculate = tools
    prices = tmp_path / "workspace" / "plain.csv"
    prices.write_text(
        "trade_date,close\n2026-11-16,100\n2026-11-17,60\n", encoding="utf-8"
    )
    returns = {
        "__data_ref__": {
            "path": str(prices),
            "column": "close",
            "index": "trade_date",
            "transform": "pct_change",
        }
    }
    result = calculate("risk", "historical_var", returns=returns)

    assert result["ok"] is True, result
    assert result["result"] == pytest.approx(0.4)
    [source] = result["input_sources"]
    assert source["sampled"] is False
    assert source["output_rows"] == 1
