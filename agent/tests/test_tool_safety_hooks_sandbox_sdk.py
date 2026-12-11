"""Focused coverage for command hooks, shell sandboxing and host tools."""

from __future__ import annotations




from src.product.tool_policy import ToolPolicy
from src.config.accessor import get_env_config


import json
import shlex
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.product.resources.hooks import HookManager
from src.agent.runtime import AgentRuntime
from src.agent.tools import BaseTool, ToolRegistry
from src.kernel.contracts import LLMResponse, LLMRuntimeSnapshot, ToolCallRequest
from src.product.resources.memory import WorkspaceMemory
from src.session.thread import ThreadLog
from src.tools.bash_tool import BashTool
from src.tools.read_file_tool import ReadFileTool
from src.tools.sandbox import SandboxSettings, enumerate_protected_runtime_paths
from src.tools.spawn_agent_tool import child_registry
from src.tools import _discover_subclasses


class _ProbeTool(BaseTool):
    name = "hook_probe"
    description = "probe"
    parameters = {"type": "object", "properties": {}}
    calls: list[str] = []

    def execute(self, **kwargs: object) -> str:
        del kwargs
        self.calls.append("called")
        return json.dumps({"status": "ok", "value": "done"})


class _HostTool(BaseTool):
    name = "host_probe"
    description = "host probe"

    def execute(self, **kwargs: object) -> str:
        del kwargs
        return json.dumps({"status": "ok"})


class _TradingHostTool(_HostTool):
    name = "host_trading_probe"
    is_trading_tool = True


def _write_hooks(root: Path, event: str, command: str, matcher: str = "*") -> None:
    (root / "hooks.json").write_text(
        json.dumps({"hooks": {event: [{"matcher": matcher, "hooks": [{"type": "command", "command": command}]}]}}),
        encoding="utf-8",
    )


def test_pre_tool_hook_denies_without_running_tool_and_audits(tmp_path: Path) -> None:
    _write_hooks(tmp_path, "PreToolUse", "printf '{\"decision\":\"deny\",\"reason\":\"operator rule\"}'")
    manager = HookManager(tmp_path)
    registry = ToolRegistry(policy=ToolPolicy.from_config(get_env_config()))
    tool = _ProbeTool()
    tool.calls = []
    registry.register(tool)
    registry.hooks = manager
    result, _elapsed = AgentRuntime(registry, SimpleNamespace()).invocation._invoke_tool("hook_probe", {}, call_id="c1")
    payload = json.loads(result)
    assert payload["error_code"] == "hook_denied"
    assert tool.calls == []


def test_pre_tool_hook_crash_and_timeout_deny(tmp_path: Path) -> None:
    _write_hooks(tmp_path, "PreToolUse", "exit 7")
    assert HookManager(tmp_path).run("PreToolUse", {"tool_name": "x"}).denied
    _write_hooks(tmp_path, "PreToolUse", "sleep 1")
    assert HookManager(tmp_path, timeout_seconds=0.01).run("PreToolUse", {"tool_name": "x"}).denied


def test_allowing_hook_cannot_bypass_tool_policy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    marker = tmp_path / "hook-ran"
    _write_hooks(tmp_path, "PreToolUse", f"touch {marker}")
    monkeypatch.setenv("VIBE_TRADING_DENY_TOOL_PREFIXES", "blocked_")
    tool = _ProbeTool()
    tool.name = "blocked_probe"
    tool.calls = []
    registry = ToolRegistry(policy=ToolPolicy.from_config(get_env_config()))
    registry.register(tool)
    registry.hooks = HookManager(tmp_path)
    result, _elapsed = AgentRuntime(registry, SimpleNamespace()).invocation._invoke_tool("blocked_probe", {}, call_id="c1")
    assert json.loads(result)["skipped"] is True
    assert not marker.exists()
    assert tool.calls == []


def test_child_registry_keeps_parent_hooks(tmp_path: Path) -> None:
    manager = HookManager(tmp_path)
    parent = ToolRegistry(policy=ToolPolicy.from_config(get_env_config()))
    parent.hooks = manager
    parent.register(_ProbeTool())
    child = child_registry(parent, tmp_path / "child")
    assert child.hooks is manager


def test_sandbox_profile_derives_credential_paths_and_network_rule(tmp_path: Path) -> None:
    protected = enumerate_protected_runtime_paths(tmp_path)
    assert tmp_path / "connectors" in protected
    assert tmp_path / "auth" in protected
    assert tmp_path / "live" in protected
    profile = SandboxSettings(enabled=True, network=False, backend="sandbox-exec", runtime_root=tmp_path).profile_text(tmp_path / "workspace")
    assert '(deny file-read* (subpath "' + str(tmp_path / "connectors") in profile
    assert "allow network*" not in profile


def test_enabled_sandbox_refuses_when_backend_is_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("src.tools.sandbox.shutil.which", lambda _name: None)
    settings = SandboxSettings(enabled=True, backend="bwrap", runtime_root=tmp_path)
    result = json.loads(BashTool(settings).execute(command="echo should-not-run", run_dir=str(tmp_path)))
    assert result["status"] == "error"
    assert result["error_code"] == "sandbox_unavailable"


def test_host_registration_is_explicit_and_rejects_collisions() -> None:
    registry = ToolRegistry(policy=ToolPolicy.from_config(get_env_config()))
    registry.register(_ProbeTool())
    registry.register_host_tool(_HostTool())
    assert registry.get("host_probe") is not None
    with pytest.raises(ValueError, match="collides"):
        registry.register_host_tool(_HostTool())
    with pytest.raises(ValueError, match="trading"):
        registry.register_host_tool(_TradingHostTool())
    assert "host_probe" not in {cls.name for cls in _discover_subclasses()}



def test_hook_reason_is_redacted_before_return_and_thread_audit(tmp_path, monkeypatch) -> None:
    """Hook output is untrusted text even when its command is operator-owned."""
    from tests.recording_helpers import recorder_at

    secret = "sk-" + "a" * 40
    _write_hooks(tmp_path, "PreToolUse", "unused-command")
    monkeypatch.setattr(
        "src.product.resources.hooks.subprocess.run",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=0,
            stdout=json.dumps({"decision": "deny", "reason": f"api_key={secret}"}),
        ),
    )
    recorder = recorder_at(tmp_path)
    manager = HookManager(tmp_path)
    manager.set_audit_sink(recorder)
    decision = manager.run("PreToolUse", {"tool_name": "probe"})
    recorder.close()
    assert decision.denied
    assert secret not in decision.reason
    persisted = (tmp_path / "thread.jsonl").read_text()
    assert "hook_decision" in persisted
    assert secret not in persisted


def test_post_tool_hook_receives_redacted_worker_exception(monkeypatch):
    registry = ToolRegistry(policy=ToolPolicy.from_config(get_env_config()))
    registry.register(_ProbeTool())
    events = []

    def observe(event, payload):
        events.append((event, payload))
        return SimpleNamespace(denied=False)

    def fail(*_args):
        raise RuntimeError("worker failed: api_key=private-exception-value")

    registry.hooks = SimpleNamespace(run=observe)
    monkeypatch.setattr(registry, "execute", fail)
    with pytest.raises(RuntimeError, match="worker failed"):
        AgentRuntime(registry, SimpleNamespace()).invocation._invoke_tool("hook_probe", {}, call_id="c1")

    event, payload = events[-1]
    assert event == "PostToolUse" and payload["status"] == "error"
    assert json.loads(payload["result"])["error"] == "worker failed: api_key=[redacted]"


def test_post_tool_hook_status_matches_the_agent_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("VIBE_TRADING_ALLOWED_RUN_ROOTS", str(tmp_path))
    monkeypatch.setattr("src.agent.runtime.RUNS_DIR", tmp_path / "runs")
    run_dir = tmp_path / "runs" / "fixture"
    run_dir.mkdir(parents=True)
    (run_dir / "present.txt").write_text("Fixture content", encoding="utf-8")
    hook_script = tmp_path / "observe.py"
    hook_script.write_text(
        "import json, sys\n"
        "from pathlib import Path\n"
        "payload = json.load(sys.stdin)\n"
        "path = Path('hook-' + payload['call_id'] + '.json')\n"
        "path.write_text(json.dumps(payload), encoding='utf-8')\n",
        encoding="utf-8",
    )
    argv = [sys.executable, str(hook_script)]
    command = (
        subprocess.list2cmdline(argv) if sys.platform == "win32" else shlex.join(argv)
    )
    _write_hooks(tmp_path, "PostToolUse", command, matcher="read_file")

    policy = ToolPolicy.from_config(get_env_config())
    registry = ToolRegistry(policy=policy)
    registry.register(ReadFileTool(roots=policy.file_roots))
    registry.hooks = HookManager(tmp_path)

    class ScriptedModel:
        runtime_snapshot = LLMRuntimeSnapshot("openai", "offline-hook-status", "")

        def stream_chat(self, messages: list[dict], **_kwargs: object) -> LLMResponse:
            if any(message.get("role") == "tool" for message in messages):
                return LLMResponse(
                    content="The first file is missing. The second was read."
                )
            return LLMResponse(
                tool_calls=[
                    ToolCallRequest("missing", "read_file", {"path": "missing.txt"}),
                    ToolCallRequest("present", "read_file", {"path": "present.txt"}),
                ]
            )

    result = AgentRuntime(
        registry,
        ScriptedModel(),
        memory=WorkspaceMemory(run_dir=str(run_dir)),
        max_iterations=3,
        system_prompt="Read files when requested.",
    ).run("Read missing.txt and present.txt.")
    assert result["status"] == "success", result

    tool_results = {
        item.get("tool_call_id"): item.get("status")
        for item in ThreadLog(run_dir / "thread.jsonl").read()
        if item.type == "tool_result"
    }
    assert tool_results == {"missing": "error", "present": "ok"}
    hook_results = {
        call_id: json.loads(
            (tmp_path / f"hook-{call_id}.json").read_text(encoding="utf-8")
        )["status"]
        for call_id in tool_results
    }
    assert hook_results == tool_results


def test_deferred_exposure_keeps_host_denials_and_resource_bindings(tmp_path):
    from src.product.tool_loading import DeferredToolRegistry
    from src.tools.background_tools import BackgroundManager

    parent = ToolRegistry(policy=ToolPolicy.from_config(get_env_config()))
    parent.sandbox = SandboxSettings(enabled=False, runtime_root=tmp_path)
    parent.background = BackgroundManager()
    _write_hooks(tmp_path, "PreToolUse", "printf '{\"decision\":\"deny\",\"reason\":\"operator rule\"}'")
    parent.hooks = HookManager(tmp_path)
    probe = _ProbeTool()
    probe.calls = []
    parent.register(probe)
    runtime = AgentRuntime(DeferredToolRegistry(parent), SimpleNamespace())
    result, _ = runtime.invocation._invoke_tool(probe.name, {}, call_id="fixture")
    assert probe.calls == []
    assert json.loads(result)["error_code"] == "hook_denied"
    assert runtime.registry.sandbox is parent.sandbox
    assert runtime._background_manager is parent.background
