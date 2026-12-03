"""Agent history reads and commands must reflect the current local catalog."""

import json
from threading import Event
from types import SimpleNamespace

import pytest

from src.agent.runtime import AgentRuntime
from src.agent.tools import ToolRegistry
from src.config.accessor import get_env_config
from src.data_gateway.history_store import HistoryStore
from src.kernel.contracts import LLMResponse, ToolCallRequest
from src.product.context import ContextBuilder
from src.product.tool_policy import ToolPolicy
from src.session.compaction_ops import KEEP_RECENT
from src.swarm import node
from src.swarm.models import SwarmAgentSpec, SwarmTask
from src.tools.history_data_tool import HistoryDataTool
from tests.recording_helpers import recorder_at, run_recorded_tools


HISTORY_REQUEST = {
    "codes": ["AAPL.US"],
    "start_date": "2025-01-02",
    "end_date": "2025-01-02",
    "interval": "1D",
}
HISTORY_ROW = {
    "symbol": "AAPL.US",
    "time": "2025-01-02",
    "close": 100.0,
    "volume": 1_000,
}
HISTORY_PROVENANCE = {
    "source": "fixture",
    "quote_currency": "USD",
    "volume_unit": "shares",
    "adjustment": "raw",
    "timezone": "America/New_York",
    "timestamp_basis": "session_date",
    "coverage_verified": True,
}


@pytest.fixture
def catalog(tmp_path, monkeypatch):
    entered, release = Event(), Event()

    def fetch(symbol, start, end, interval):
        assert (symbol, start, end, interval) == (
            "AAPL.US",
            "2025-01-02",
            "2025-01-02",
            "1D",
        )
        entered.set()
        if not release.wait(5):
            raise AssertionError("Fixture did not release the history worker")
        return [HISTORY_ROW], HISTORY_PROVENANCE

    store = HistoryStore(tmp_path / "history", fetcher=fetch)
    monkeypatch.setattr(
        "src.data_gateway.history_store.get_history_store", lambda: store
    )
    try:
        yield store, entered, release
    finally:
        release.set()
        store.close()


@pytest.fixture
def history_turn(tmp_path):
    registry = ToolRegistry(policy=ToolPolicy.from_config(get_env_config()))
    registry.register(HistoryDataTool())
    agent = AgentRuntime(registry=registry, llm=SimpleNamespace())
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    agent.memory.run_dir = str(run_dir)
    recorder = recorder_at(run_dir)
    messages = []
    iteration = 0

    def call(action, **kwargs):
        nonlocal iteration
        iteration += 1
        request = ToolCallRequest(
            f"history-{iteration}", "history_data", {"action": action, **kwargs}
        )
        run_recorded_tools(
            agent, [request], ContextBuilder, messages, recorder, iteration
        )
        assert messages[-1]["tool_call_id"] == request.id
        return json.loads(messages[-1]["content"])

    try:
        yield agent, call, messages, recorder
    finally:
        recorder.close()


def finish_download(store, job, release):
    future = store.futures[job]
    release.set()
    future.result(timeout=5)
    assert store.status(job)["state"] == "complete"
    page = store.read(job, 0, 1)
    assert page["rows"] == [HISTORY_ROW]
    provenance = page["provenance"]["AAPL.US"][0]
    assert {key: provenance[key] for key in HISTORY_PROVENANCE} == HISTORY_PROVENANCE


@pytest.mark.parametrize("compact", [False, True])
def test_agent_history_poll_reaches_completed_catalog(catalog, history_turn, compact):
    store, entered, release = catalog
    agent, call, messages, recorder = history_turn
    job = call("create", **HISTORY_REQUEST)["data"]["id"]
    assert call("start", job=job)["ok"]
    assert entered.wait(5)
    assert call("status", job=job)["data"]["state"] == "running"
    finish_download(store, job, release)

    if compact:
        first_poll = messages[-1]
        for index in range(KEEP_RECENT):
            messages.append(
                ContextBuilder.format_tool_result(
                    f"padding-{index}", "padding", "x" * 200
                )
            )
        agent._context_compactor._microcompact_and_unblock(messages, recorder, 4)
        assert first_poll["content"].startswith("[CLEARED FROM CONTEXT:")

    current = call("status", job=job)
    assert current.get("ok") is True, current
    assert current["data"]["state"] == "complete", current
    assert current["data"]["rows"] == 1
    assert "_vibe_replay" not in current


def test_agent_history_reapplies_pin_and_observes_deletion(catalog, history_turn):
    store, _, _ = catalog
    _, call, _, _ = history_turn
    job = call("create", **HISTORY_REQUEST)["data"]["id"]
    assert call("status", job=job)["data"]["state"] == "paused"
    assert call("pin", job=job)["data"]["pinned"] == 1
    assert call("unpin", job=job)["data"]["pinned"] == 0
    repinned = call("pin", job=job)
    assert store.status(job)["pinned"] == 1, repinned
    assert repinned["data"]["pinned"] == 1
    assert call("delete", job=job)["data"] == {"deleted": job}
    assert store.status() == []
    missing = call("status", job=job)
    assert missing == {"ok": False, "error": "History dataset not found or expired"}
    replacement = call("create", **HISTORY_REQUEST)["data"]["id"]
    assert replacement != job
    assert [item["id"] for item in store.status()] == [replacement]


def test_swarm_worker_history_executes_each_call_against_catalog(
    catalog, tmp_path, monkeypatch
):
    store, entered, release = catalog
    job = store.create(**HISTORY_REQUEST)["id"]
    observed = {}

    def lifecycle():
        start = yield "start"
        assert start["ok"] and entered.wait(5)
        observed["running"] = yield "status"
        finish_download(store, job, release)
        observed["finished"] = yield "status"
        observed["delete"] = yield "delete"
        observed["missing"] = yield "status"

    class ScriptedModel:
        def __init__(self):
            self.commands = lifecycle()
            self.step = 0

        def stream_chat(self, messages, **kwargs):
            last = next(
                (msg for msg in reversed(messages) if msg["role"] == "tool"), None
            )
            result = json.loads(last["content"]) if last else None
            try:
                action = self.commands.send(result)
            except StopIteration:
                return LLMResponse(
                    content="History lifecycle checked.", finish_reason="stop"
                )
            self.step += 1
            return LLMResponse(
                tool_calls=[
                    ToolCallRequest(
                        f"history-{self.step}",
                        "history_data",
                        {"action": action, "job": job},
                    )
                ],
                finish_reason="tool_calls",
            )

        def close(self):
            pass

    def local_registry(*, policy, **kwargs):
        registry = ToolRegistry(policy=policy)
        registry.register(HistoryDataTool())
        return registry

    monkeypatch.setattr("src.tools.build_registry", local_registry)
    monkeypatch.setattr(node, "ChatLLM", lambda **kwargs: ScriptedModel())
    result = node.run_node(
        SwarmAgentSpec(
            id="analyst",
            role="Analyst",
            system_prompt="Check historical data.",
            tools=["history_data"],
            max_iterations=7,
        ),
        SwarmTask(
            id="history", agent_id="analyst", prompt_template="Check the history job."
        ),
        {},
        {},
        tmp_path / "swarm",
        policy=ToolPolicy.from_config(get_env_config()),
    )
    assert result.status == "completed", result
    assert observed["running"]["data"]["state"] == "running"
    assert observed["finished"]["data"]["state"] == "complete", observed["finished"]
    assert observed["finished"]["data"]["rows"] == 1
    assert observed["delete"]["data"] == {"deleted": job}
    assert observed["missing"] == {
        "ok": False,
        "error": "History dataset not found or expired",
    }
    assert store.status() == []
