"""A valid retry can recover two observations after duplicate SDK call IDs."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from copy import deepcopy
from pathlib import Path

import pytest
from langchain_core.messages import AIMessageChunk

from src.agent.runtime import AgentRuntime
from src.agent.tools import ToolRegistry
from src.config.accessor import get_env_config
from src.product.resources.memory import WorkspaceMemory
from src.product.tool_policy import ToolPolicy
from src.session.thread import ThreadLog
from src.tools.read_file_tool import ReadFileTool
from tests.provider_helpers import chat_with_adapter


class ScriptedAdapter:
    """Yield duplicate IDs once, then valid IDs if the same request is retried."""

    _llm_type = "openai-chat"

    def __init__(
        self,
        duplicate_first: bool,
        check_retry: Callable[[], None],
        *,
        tool_finish_reason: str = "tool_calls",
    ) -> None:
        self.duplicate_first = duplicate_first
        self.check_retry = check_retry
        self.tool_finish_reason = tool_finish_reason
        self.requests: list[list[dict]] = []

    def bind_tools(self, tools: list[dict]) -> ScriptedAdapter:
        assert any(tool["function"]["name"] == "read_file" for tool in tools)
        return self

    def stream(
        self, messages: list[dict], **_kwargs: object
    ) -> Iterator[AIMessageChunk]:
        self.requests.append(deepcopy(messages))
        results = [message for message in messages if message["role"] == "tool"]
        if results:
            observed = [
                json.loads(message["content"])["content"] for message in results
            ]
            yield AIMessageChunk(
                content="Observed " + " and ".join(observed),
                response_metadata={"finish_reason": "stop"},
            )
            return
        if self.duplicate_first and len(self.requests) == 2:
            self.check_retry()
        ids = (
            ("duplicate", "duplicate")
            if self.duplicate_first and len(self.requests) == 1
            else ("call-first", "call-second")
        )
        yield AIMessageChunk(
            content="",
            response_metadata={"finish_reason": self.tool_finish_reason},
            tool_call_chunks=[
                {
                    "index": index,
                    "id": call_id,
                    "name": "read_file",
                    "args": json.dumps({"path": path}),
                }
                for index, (call_id, path) in enumerate(
                    zip(ids, ("first.txt", "second.txt"))
                )
            ],
        )


@pytest.mark.parametrize("duplicate_first", [True, False], ids=["duplicate", "valid"])
def test_two_tool_calls_reach_model_with_unambiguous_pairing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, duplicate_first: bool
) -> None:
    monkeypatch.setenv("LANGCHAIN_PROVIDER", "openai")
    monkeypatch.setenv("VIBE_TRADING_ALLOWED_RUN_ROOTS", str(tmp_path))
    monkeypatch.setattr("src.agent.runtime.RUNS_DIR", tmp_path / "runs")
    run_dir = tmp_path / "runs" / "fixture"
    run_dir.mkdir(parents=True)
    (run_dir / "first.txt").write_text("first evidence", encoding="utf-8")
    (run_dir / "second.txt").write_text("second evidence", encoding="utf-8")

    policy = ToolPolicy.from_config(get_env_config())
    registry = ToolRegistry(policy=policy)
    read_file = ReadFileTool(roots=policy.file_roots)
    read_paths: list[str] = []
    original_read = read_file.execute

    def track_read(**kwargs: object) -> str:
        read_paths.append(str(kwargs["path"]))
        return original_read(**kwargs)

    monkeypatch.setattr(read_file, "execute", track_read)
    registry.register(read_file)
    thread = ThreadLog(run_dir / "thread.jsonl")

    def check_retry() -> None:
        assert not read_paths
        assert not any(
            item.type == "assistant" and item.get("tool_calls")
            for item in thread.read()
        )

    provider = ScriptedAdapter(duplicate_first, check_retry)
    runtime = AgentRuntime(
        registry,
        chat_with_adapter(provider, model="offline"),
        memory=WorkspaceMemory(run_dir=str(run_dir)),
        max_iterations=3,
        system_prompt="Use tools to read the requested files.",
    )
    runtime.request_backoff = lambda _failure_streak: 0.0
    outcome = runtime.run("Read first.txt and second.txt.")

    assert outcome["status"] == "success", outcome
    items = thread.read()
    durable = [item.get("tool_call_id") for item in items if item.type == "tool_result"]
    provider_results = [
        message["tool_call_id"]
        for message in provider.requests[-1]
        if message["role"] == "tool"
    ]
    assert provider_results == durable, {
        "durable": durable,
        "provider": provider_results,
    }
    assert provider_results == ["call-first", "call-second"]
    assert sorted(read_paths) == ["first.txt", "second.txt"]
    assistant_blocks = [
        item.get("tool_calls")
        for item in items
        if item.type == "assistant" and item.get("tool_calls")
    ]
    assert [[call["id"] for call in block] for block in assistant_blocks] == [durable]
    assert "first evidence and second evidence" in outcome["content"]
    assert len(provider.requests) == (3 if duplicate_first else 2)


def test_content_filter_is_reported_with_duplicate_ids() -> None:
    adapter = ScriptedAdapter(True, lambda: None, tool_finish_reason="content_filter")
    response = chat_with_adapter(adapter, model="offline").stream_chat(
        [{"role": "user", "content": "Read a fixture."}]
    )
    assert response.content_filter_triggered is True
