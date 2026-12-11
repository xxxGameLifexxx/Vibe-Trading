"""A follow-up can find the only indexed copy of an earlier real backtest."""

import hashlib
import json
import shutil
import socket
from datetime import date, timedelta
from pathlib import Path

import pytest

from src.agent import runtime
from src.agent.tools import ToolRegistry
from src.config.env_schema import EnvConfig
from src.kernel.contracts import LLMResponse, ToolCallRequest
from src.product.resources.memory import WorkspaceMemory
from src.product.tool_policy import ToolPolicy
from src.tools.backtest_runs_tool import BacktestRunsTool
from src.tools.backtest_tool import BacktestTool
from src.tools.run_artifact_tool import RunArtifactTool


@pytest.mark.parametrize("source", ["direct", "nested", "removed", "external"])
def test_followup_lists_an_archived_backtest_once(tmp_path, monkeypatch, source):
    def block_network(*args, **kwargs):
        raise AssertionError("the local-only reproduction attempted network access")

    monkeypatch.setattr(socket.socket, "connect", block_network)
    monkeypatch.setattr(socket, "create_connection", block_network)
    monkeypatch.setenv("VIBE_TRADING_HOME", str(tmp_path))
    runs_dir = tmp_path / "runs"
    outside_turn = tmp_path / "experiments"
    monkeypatch.setenv("VIBE_TRADING_ALLOWED_RUN_ROOTS", f"{runs_dir},{outside_turn}")
    monkeypatch.setattr(runtime, "RUNS_DIR", runs_dir)
    monkeypatch.setattr(runtime, "SESSIONS_DIR", tmp_path / "sessions")
    tool_environment = tmp_path / "offline_python"
    tool_environment.mkdir()
    (tool_environment / "sitecustomize.py").write_text(
        "import socket\nimport sys\n"
        "def deny(*args, **kwargs):\n"
        "    raise AssertionError('the offline backtest attempted socket access')\n"
        "socket.socket.connect = deny\n"
        "socket.socket.connect_ex = deny\n"
        "socket.create_connection = deny\n"
        "socket.getaddrinfo = deny\n"
        "print('offline socket guard active', file=sys.stderr)\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("PYTHONPATH", str(tool_environment))

    turn = runs_dir / "20261026_100000_aaaaaa"
    turn.mkdir(parents=True)
    parent = {"nested": turn / "experiments", "external": outside_turn}.get(source, turn)
    detached = parent / "variant-a"
    (detached / "code").mkdir(parents=True)
    (detached / "code/signal_engine.py").write_text(
        "import pandas as pd\n"
        "class SignalEngine:\n"
        "    def generate(self, data_map):\n"
        "        return {code: pd.Series(1.0, index=bars.index) for code, bars in data_map.items()}\n",
        encoding="utf-8",
    )
    days = [date(2026, 1, 5) + timedelta(days=i) for i in range(21)]
    days = [day for day in days if day.weekday() < 5]
    frame = detached / "bars.csv"
    frame.write_text(
        "date,open,high,low,close,volume\n"
        + "".join(
            f"{day},{price},{price + 1},{price - 1},{price},100000\n" for price, day in enumerate(days, start=100)
        ),
        encoding="utf-8",
    )
    manifest = detached / "frozen.json"
    manifest.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "interval": "1D",
                "frames": {"AAPL.US": {"path": frame.name, "sha256": hashlib.sha256(frame.read_bytes()).hexdigest()}},
                "sources": ["local"],
            }
        ),
        encoding="utf-8",
    )
    (detached / "config.json").write_text(
        json.dumps(
            {
                "source": "local",
                "codes": ["AAPL.US"],
                "benchmark": "AAPL.US",
                "start_date": days[0].isoformat(),
                "end_date": days[-1].isoformat(),
                "frozen_data_manifest": str(manifest),
                "initial_cash": 10000,
                "engine": "daily",
                "interval": "1D",
            }
        ),
        encoding="utf-8",
    )

    class RunBacktest:
        def stream_chat(self, messages, **kwargs):
            result = next((msg for msg in reversed(messages) if msg["role"] == "tool"), None)
            if result is None:
                return LLMResponse(
                    tool_calls=[
                        ToolCallRequest(
                            "backtest-result",
                            "backtest",
                            {"run_dir": str(detached)},
                        )
                    ],
                    finish_reason="tool_calls",
                )
            run_result = json.loads(result["content"])
            assert run_result["status"] == "ok", run_result
            return LLMResponse(content="The backtest completed and produced its run card.")

    policy = ToolPolicy.from_config(EnvConfig())
    registry = ToolRegistry(policy=policy)
    registry.register(BacktestTool(roots=policy.file_roots))
    one = runtime.AgentRuntime(
        registry=registry,
        memory=WorkspaceMemory(run_dir=str(turn)),
        llm=RunBacktest(),
        max_iterations=3,
        system_prompt="Use the configured local backtest.",
    )
    result = one.run("Run the already configured backtest.")
    assert result["status"] == "success", result
    assert "offline socket guard active" in (detached / "logs/runner_stderr.txt").read_text(encoding="utf-8")
    archive = json.loads((turn / ".archived_backtest.json").read_bytes())
    assert archive["source_run_dir"] == str(detached)
    assert (turn / "run_card.json").read_bytes() == (detached / "run_card.json").read_bytes()
    if source == "removed":
        shutil.rmtree(detached)

    # A follow-up with only the turn's runs root can still read its local copy.
    monkeypatch.setenv("VIBE_TRADING_ALLOWED_RUN_ROOTS", str(runs_dir))
    roots = ToolPolicy.from_config(EnvConfig()).file_roots
    found = json.loads(BacktestRunsTool(roots=roots).execute(run_id=turn.name))
    assert len(found["runs"]) == 1, found
    prior = found["runs"][0]["backtests"]
    assert len(prior) == 1, prior
    located = Path(prior[0]["run_dir"])
    assert located == (detached if source == "direct" else turn)
    reader = RunArtifactTool(roots=roots)
    artifact = json.loads(reader.execute(run_dir=str(located), artifact="metrics"))
    assert len(artifact["rows"]) == 1
    total_return_column = artifact["columns"].index("total_return")
    assert artifact["rows"][0][total_return_column] == pytest.approx(prior[0]["metrics"]["total_return"])
    if source == "external":
        assert json.loads(reader.execute(run_dir=str(detached), artifact="metrics"))["ok"] is False
