"""A tool batch plans later calls after an earlier mutation has finished."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.agent.tools import ToolRegistry
from src.config.accessor import get_env_config
from src.kernel.contracts import ToolCallRequest
from src.product.tool_policy import ToolPolicy
from src.tools.bash_tool import BashTool
from src.tools.read_file_tool import ReadFileTool
from src.tools.write_file_tool import WriteFileTool
from tests.test_readonly_replay_after_microcompact import (
    _Context,
    _ReadAndWriteRegistry,
    _Registry,
    _Trace,
    _loop,
)


@pytest.mark.parametrize("first_read", ["earlier_batch", "compacted", "same_batch"])
def test_a_read_after_a_write_in_the_same_batch_sees_the_new_result(
    first_read: str,
) -> None:
    registry = _ReadAndWriteRegistry()
    loop = _loop(registry)
    read = {"factor_csv": "factor.csv"}
    messages = []
    trace = _Trace()
    calls = [
        ToolCallRequest("f1", "factor_analysis", read),
        ToolCallRequest("w1", "bash", {"command": "python make_factor.py"}),
        ToolCallRequest("f2", "factor_analysis", read),
    ]
    if first_read != "same_batch":
        loop.tools.process([calls.pop(0)], _Context(), messages, trace, 1)
        assert json.loads(messages[0]["content"])["version"] == "v1"
    if first_read == "compacted":
        readable_before = loop.replay._readable_success_keys(messages)
        messages.clear()
        loop.replay._unblock_lost_readonly_results(messages, readable_before)

    loop.tools.process(calls, _Context(), messages, trace, 2)

    results = {msg["tool_call_id"]: json.loads(msg["content"]) for msg in messages}
    assert results["f2"] == {"status": "ok", "version": "v2"}
    if first_read == "compacted":
        assert list(results) == ["w1", "f2"]
    else:
        assert results["f1"]["version"] == "v1"
        assert list(results) == ["f1", "w1", "f2"]
    assert registry.execute_calls == 3


def test_a_failed_write_in_the_same_batch_keeps_the_prior_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    registry = _ReadAndWriteRegistry()
    original_execute = registry.execute

    def execute(name: str, args: dict) -> str:
        if name == "bash":
            registry.execute_calls += 1
            return '{"status":"error","error":"write rejected"}'
        return original_execute(name, args)

    monkeypatch.setattr(registry, "execute", execute)
    loop = _loop(registry)
    read = {"factor_csv": "factor.csv"}
    messages = []
    trace = _Trace()
    loop.tools.process(
        [ToolCallRequest("f1", "factor_analysis", read)], _Context(), messages, trace, 1
    )

    loop.tools.process(
        [
            ToolCallRequest("w1", "bash", {"command": "python make_factor.py"}),
            ToolCallRequest("f2", "factor_analysis", read),
        ],
        _Context(),
        messages,
        trace,
        2,
    )

    results = {msg["tool_call_id"]: json.loads(msg["content"]) for msg in messages}
    assert results["f1"]["version"] == "v1"
    assert results["w1"]["status"] == "error"
    assert results["f2"]["skipped"] is True
    assert list(results) == ["f1", "w1", "f2"]
    assert registry.execute_calls == 2


def test_a_write_reopens_a_previously_failed_read_in_the_same_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("VIBE_TRADING_ALLOWED_RUN_ROOTS", str(tmp_path))
    registry = ToolRegistry(policy=ToolPolicy.from_config(get_env_config()))
    registry.register(ReadFileTool(roots=registry.policy.file_roots))
    registry.register(WriteFileTool(roots=registry.policy.file_roots))
    loop = _loop(registry)
    loop.memory.run_dir = str(tmp_path)
    read = {"path": "report.txt"}
    messages = []
    trace = _Trace()
    for iteration in (1, 2):
        loop.tools.process(
            [ToolCallRequest(f"r{iteration}", "read_file", read)],
            _Context(),
            messages,
            trace,
            iteration,
        )
        assert "was not found" in json.loads(messages[-1]["content"])["error"]

    loop.tools.process(
        [
            ToolCallRequest("w1", "write_file", {**read, "content": "New report"}),
            ToolCallRequest("r3", "read_file", read),
        ],
        _Context(),
        messages,
        trace,
        3,
    )

    results = {msg["tool_call_id"]: json.loads(msg["content"]) for msg in messages}
    assert results["w1"]["status"] == "ok"
    assert results["r3"]["status"] == "ok", results["r3"]
    assert results["r3"]["content"] == "New report"
    assert list(results) == ["r1", "r2", "w1", "r3"]


@pytest.mark.parametrize("repair_succeeds", [True, False])
def test_mutating_tool_retry_after_repair_in_the_same_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, repair_succeeds: bool
) -> None:
    monkeypatch.setenv("VIBE_TRADING_ALLOWED_RUN_ROOTS", str(tmp_path))
    registry = ToolRegistry(policy=ToolPolicy.from_config(get_env_config()))
    shell = BashTool(sandbox=registry.policy.sandbox)
    registry.register(shell)
    registry.register(WriteFileTool(roots=registry.policy.file_roots))
    loop = _loop(registry)
    loop.memory.run_dir = str(tmp_path)
    script = tmp_path / "make_factor.py"
    script.write_text("broken", encoding="utf-8")
    attempts = []

    def run_script(**_kwargs: object) -> str:
        attempts.append(script.read_text(encoding="utf-8"))
        return json.dumps({"status": "ok" if attempts[-1] == "fixed" else "error"})

    monkeypatch.setattr(shell, "execute", run_script)
    args = {"command": "python make_factor.py"}
    messages = []
    trace = _Trace()
    for iteration in (1, 2):
        loop.tools.process(
            [ToolCallRequest(f"sh{iteration}", "bash", args)],
            _Context(),
            messages,
            trace,
            iteration,
        )
        assert json.loads(messages[-1]["content"]) == {"status": "error"}

    repair_args = {"path": script.name}
    if repair_succeeds:
        repair_args["content"] = "fixed"
    loop.tools.process(
        [
            ToolCallRequest("repair", "write_file", repair_args),
            ToolCallRequest("sh3", "bash", args),
        ],
        _Context(),
        messages,
        trace,
        3,
    )

    results = {msg["tool_call_id"]: json.loads(msg["content"]) for msg in messages}
    if repair_succeeds:
        assert results["repair"]["status"] == "ok"
        assert results["sh3"] == {"status": "ok"}
        assert attempts == ["broken", "broken", "fixed"]
    else:
        assert results["repair"]["status"] == "error"
        assert results["sh3"]["skipped"] is True
        assert attempts == ["broken", "broken"]
    assert list(results) == ["sh1", "sh2", "repair", "sh3"]


@pytest.mark.parametrize("repeatable", [False, True])
def test_mutating_calls_in_the_same_batch_respect_repeatability(
    repeatable: bool,
) -> None:
    registry = _Registry(readonly=False, repeatable=repeatable)
    loop = _loop(registry)
    messages = []

    loop.tools.process(
        [ToolCallRequest(call_id, "mutation", {}) for call_id in ("m1", "m2")],
        _Context(),
        messages,
        _Trace(),
        1,
    )

    assert [msg["tool_call_id"] for msg in messages] == ["m1", "m2"]
    assert registry.execute_calls == (2 if repeatable else 1)
    assert json.loads(messages[-1]["content"]).get("skipped", False) == (not repeatable)
