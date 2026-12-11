"""Reproduce an Agent receipt used by its advertised follow-up tool."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from src.agent import runtime as runtime_module
from src.agent.runtime import AgentRuntime
from src.agent.tools import ToolRegistry
from src.config.accessor import get_env_config
from src.kernel.contracts import LLMResponse, ToolCallRequest
from src.product.tool_policy import ToolPolicy
from src.tools.options_payoff_tool import OptionsPayoffTool
from src.tools.quantlib_tool import QuantlibCallTool
from src.tools.read_file_tool import ReadFileTool


@pytest.mark.parametrize(
    "session_id", ["research-session", ""], ids=["named", "anonymous"]
)
def test_reuse_offloaded_payoff_from_agent_receipt(tmp_path, monkeypatch, session_id):
    monkeypatch.setattr(runtime_module, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(runtime_module, "SESSIONS_DIR", tmp_path / "sessions")
    policy = ToolPolicy.from_config(get_env_config())
    policy = replace(
        policy, file_roots=replace(policy.file_roots, runtime_root=tmp_path)
    )
    registry = ToolRegistry(policy=policy)
    registry.register(OptionsPayoffTool())
    registry.register(ReadFileTool(roots=policy.file_roots))
    registry.register(QuantlibCallTool(roots=policy.file_roots))
    payoff = ToolCallRequest(
        id="payoff",
        name=OptionsPayoffTool.name,
        arguments={
            "legs": [{"option_type": "call", "strike": 110, "qty": -1, "premium": 3.0}],
            "underlying_qty": 1,
            "entry_spot": 100.0,
            "spot_points": 501,
            "expiry_days": 7,
            "price_as_of": "2026-11-12",
            "commission_rate": 0,
        },
    )
    seen = {}

    class Model:
        def stream_chat(self, messages, **kwargs):
            results = {
                message["tool_call_id"]: json.loads(message["content"])
                for message in messages
                if message.get("role") == "tool"
            }
            seen.update(results)
            if "payoff" not in results:
                return LLMResponse(tool_calls=[payoff])
            if "comparison" not in results:
                assert "_result_file" in results["payoff"], results["payoff"]
                source = results["payoff"]["_result_file"]
                return LLMResponse(
                    tool_calls=[
                        ToolCallRequest(
                            id="read",
                            name="read_file",
                            arguments={
                                "path": f'{source["parts_relative_dir"]}/1.txt',
                            },
                        ),
                        ToolCallRequest(
                            id="comparison",
                            name="quantlib_call",
                            arguments={
                                "action": "call",
                                "module": "units",
                                "function": "compare_rates",
                                "kwargs": {
                                    "left": {
                                        "__data_ref__": {
                                            "path": source["path"],
                                            "sha256": source["sha256"],
                                            "pointer": "/calculation_basis/max_profit_return",
                                        }
                                    },
                                    "right": 0.1,
                                },
                            },
                        ),
                    ]
                )
            return LLMResponse(
                content="I checked the payoff and its calculation basis."
            )

    agent = AgentRuntime(registry=registry, llm=Model(), max_iterations=4)
    result = agent.run(
        "Compare the maximum profit return to 10 percent.", session_id=session_id
    )
    assert result["status"] == "success", result
    source = seen["payoff"]["_result_file"]
    assert Path(source["path"]).is_file()
    assert seen["read"]["status"] == "ok", seen["read"]
    assert seen["comparison"]["ok"], seen["comparison"].get("error")
    run_dir = Path(result["run_dir"])
    assert run_dir / source["relative_path"] == Path(source["path"])
    assert seen["comparison"]["result"][
        "difference_percentage_points"
    ] == pytest.approx(3.0)
    assert seen["comparison"]["input_sources"][0]["sha256"] == source["sha256"]


def test_calculation_artifact_reference_stays_within_readable_roots(tmp_path):
    policy = ToolPolicy.from_config(get_env_config())
    roots = replace(policy.file_roots, runtime_root=tmp_path)
    run_dir = tmp_path / "runs" / "research"
    run_dir.mkdir(parents=True)
    outside_file = tmp_path / "outside.json"
    outside_file.write_text("0.13", encoding="utf-8")
    result = json.loads(
        QuantlibCallTool(roots=roots).execute(
            action="call",
            module="units",
            function="compare_rates",
            kwargs={
                "left": {"__data_ref__": {"path": str(outside_file)}},
                "right": 0.1,
            },
            run_dir=str(run_dir),
        )
    )
    assert result["ok"] is False
    assert "not in allowed file roots" in result["error"]
