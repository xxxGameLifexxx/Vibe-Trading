"""A Swarm worker must be able to poll its own background task to completion."""

import json
import os
import socket
import time

import pytest

from src.config.accessor import get_env_config
from src.kernel.contracts import LLMResponse, ToolCallRequest
from src.product.tool_policy import ToolPolicy
from src.swarm import node
from src.swarm.models import SwarmAgentSpec, SwarmTask
from src.tools.background_tools import BackgroundScope, get_background_manager


pytestmark = pytest.mark.skipif(os.name == "nt", reason="fixture uses POSIX shell syntax")


@pytest.mark.parametrize("exit_code, terminal_status", [(0, "completed"), (7, "error")])
def test_swarm_rechecks_a_background_task_after_it_finishes(tmp_path, monkeypatch, exit_code, terminal_status):
    def block_network(*args, **kwargs):
        raise AssertionError("the local-only reproduction attempted network access")

    monkeypatch.setattr(socket.socket, "connect", block_network)
    monkeypatch.setattr(socket, "create_connection", block_network)
    monkeypatch.setenv("VIBE_TRADING_HOME", str(tmp_path / "state"))
    monkeypatch.setenv("VIBE_TRADING_ALLOWED_RUN_ROOTS", str(tmp_path))
    monkeypatch.setenv("VIBE_TRADING_ENABLE_SHELL_TOOLS", "true")
    run_dir = tmp_path / "run"
    workspace = node.agent_artifact_dir(run_dir, "researcher", "collect")
    scope = BackgroundScope(f"swarm:{run_dir.resolve()}:researcher:collect", "collect")
    background = get_background_manager().for_scope(scope)
    gate = workspace / "release.txt"
    task_id = None
    polls = []

    class ScriptedModel:
        def __init__(self):
            self.step = 0

        def close(self):
            pass

        def stream_chat(self, messages, **kwargs):
            nonlocal task_id
            self.step += 1
            if self.step == 1:
                command = (
                    f"while [ ! -f release.txt ]; do sleep 0.02; done; printf 'Research finished\\n'; exit {exit_code}"
                )
                return LLMResponse(
                    tool_calls=[
                        ToolCallRequest(
                            "start",
                            "background_run",
                            {"command": command},
                        )
                    ],
                    finish_reason="tool_calls",
                )
            last_tool = next(message for message in reversed(messages) if message["role"] == "tool")
            result = json.loads(last_tool["content"])
            if self.step == 2:
                assert result["status"] == "ok", result
                task_id = result["task_id"]
            else:
                polls.append(result)
                if self.step == 3:
                    assert result["status"] == "running", result
                    gate.touch()
                    deadline = time.monotonic() + 4
                    while True:
                        state = json.loads(background.check(task_id))
                        if state["status"] not in {"running", "cancelling"}:
                            break
                        if time.monotonic() >= deadline:
                            pytest.fail("the real background command did not finish after release")
                        time.sleep(0.01)
                    assert state["status"] == terminal_status, state
                else:
                    return LLMResponse(content="Finished the background status checks.", finish_reason="stop")
            return LLMResponse(
                tool_calls=[
                    ToolCallRequest(
                        f"poll-{self.step}",
                        "check_background",
                        {
                            "task_id": task_id,
                        },
                    )
                ],
                finish_reason="tool_calls",
            )

    monkeypatch.setattr(node, "ChatLLM", lambda **kwargs: ScriptedModel())
    try:
        result = node.run_node(
            SwarmAgentSpec(
                id="researcher",
                role="Researcher",
                system_prompt="Check the result.",
                tools=["background_run", "check_background"],
                max_iterations=6,
            ),
            SwarmTask(id="collect", agent_id="researcher", prompt_template="Wait for the research result."),
            {},
            {},
            run_dir,
            include_shell_tools=True,
            policy=ToolPolicy.from_config(get_env_config()),
        )
    finally:
        pending = background.cancel_all(timeout=2)["pending"]
    assert not pending
    assert result.status == "completed", result
    assert [poll["status"] for poll in polls] == ["running", terminal_status], polls
    assert polls[1]["result"] == "Research finished"
    assert polls[1]["exit_code"] == exit_code
