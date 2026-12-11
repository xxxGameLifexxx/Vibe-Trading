"""Swarm must not reuse a file observation after the worker rewrites it."""

from __future__ import annotations

import json

import pytest

from src.config.accessor import get_env_config
from src.kernel.contracts import LLMResponse, ToolCallRequest
from src.product.tool_policy import ToolPolicy
from src.session.thread import ThreadLog
from src.swarm import node, runtime
from src.swarm.models import SwarmAgentSpec, SwarmTask
from src.swarm.store import SwarmStore


class ScriptedModel:
    def __init__(self, responses):
        self._responses = iter(responses)

    def stream_chat(self, messages, **kwargs):
        response = next(self._responses)
        if isinstance(response, Exception):
            raise response
        return response

    def close(self):
        pass


def tool_call(call_id, name, **arguments):
    return LLMResponse(
        tool_calls=[ToolCallRequest(call_id, name, arguments)],
        finish_reason="tool_calls",
    )


@pytest.fixture()
def draft(tmp_path, monkeypatch):
    monkeypatch.setenv("VIBE_TRADING_ALLOWED_RUN_ROOTS", str(tmp_path))
    agent = SwarmAgentSpec(
        id="analyst",
        role="Analyst",
        system_prompt="Research",
        tools=["read_file", "write_file", "remember"],
        max_iterations=5,
        max_retries=1,
    )
    task = SwarmTask(
        id="task",
        agent_id=agent.id,
        prompt_template="Revise and verify the research note.",
    )
    workspace = node.agent_artifact_dir(tmp_path, agent.id, task.id)
    workspace.mkdir(parents=True)
    note = workspace / "research.md"
    note.write_text("Draft analysis", encoding="utf-8")
    return agent, task, note


def tool_results(tmp_path, agent, task):
    return {
        item.get("tool_call_id"): json.loads(item.get("content"))
        for item in ThreadLog(node.node_thread(tmp_path, agent.id, task.id)).read()
        if item.type == "tool_result"
    }


@pytest.mark.parametrize(
    "retry", [False, True], ids=["same-attempt", "checkpoint-retry"]
)
def test_worker_verifies_rewritten_research_note(tmp_path, monkeypatch, draft, retry):
    agent, task, note = draft
    first_steps = [
        tool_call("before", "read_file", path=note.name),
        tool_call(
            "rewrite", "write_file", path=note.name, content="Completed analysis"
        ),
    ]
    last_steps = [
        tool_call("after", "read_file", path=note.name),
        LLMResponse(content="Research note reviewed.", finish_reason="stop"),
    ]
    policy = ToolPolicy.from_config(get_env_config())
    if retry:
        models = iter(
            [
                ScriptedModel(
                    [*first_steps, RuntimeError("Scripted stream disconnected")]
                ),
                ScriptedModel(last_steps),
            ]
        )
        monkeypatch.setattr(node, "ChatLLM", lambda **_: next(models))
        monkeypatch.setattr(runtime, "_worker_retry_delay_s", lambda _: 0)
        events = []
        host = runtime.SwarmRuntime(store=SwarmStore(tmp_path), policy=policy)
        result = host._run_node_with_retries(
            agent, task, {}, {}, tmp_path, events.append, "run"
        )
        assert [
            e.type for e in events if e.type in {"task_retry", "worker_resumed"}
        ] == [
            "task_retry",
            "worker_resumed",
        ]
    else:
        model = ScriptedModel([*first_steps, *last_steps])
        monkeypatch.setattr(node, "ChatLLM", lambda **_: model)
        result = node.run_node(agent, task, {}, {}, tmp_path, policy=policy)
    assert result.status == "completed", result.error
    assert note.read_text(encoding="utf-8") == "Completed analysis"
    results = tool_results(tmp_path, agent, task)
    assert results["rewrite"]["status"] == "ok"
    assert results["before"]["content"] == "Draft analysis"
    assert results["after"]["content"] == "Completed analysis"
    assert "_vibe_repeat" not in results["after"]


@pytest.mark.parametrize("mutation", ["failed-write", "remember"])
def test_worker_reuses_reads_after_other_outcomes(
    tmp_path, monkeypatch, draft, mutation
):
    agent, task, note = draft
    if mutation == "failed-write":
        intervening_call = tool_call("intervening", "write_file", path=note.name)
        expected_status = "error"
    else:
        intervening_call = tool_call(
            "intervening",
            "remember",
            action="save",
            title="Swarm cache control",
            content="A note independent of the workspace file",
        )
        expected_status = "ok"

    model = ScriptedModel(
        [
            tool_call("first", "read_file", path=note.name),
            intervening_call,
            tool_call("repeat", "read_file", path=note.name),
            LLMResponse(content="Research note reviewed.", finish_reason="stop"),
        ]
    )
    monkeypatch.setattr(node, "ChatLLM", lambda **_: model)
    result = node.run_node(
        agent, task, {}, {}, tmp_path, policy=ToolPolicy.from_config(get_env_config())
    )
    assert result.status == "completed", result.error
    results = tool_results(tmp_path, agent, task)
    assert results["intervening"]["status"] == expected_status
    assert results["repeat"] == {**results["first"], "_vibe_repeat": True}
