"""Persistent research notes keep their identity when filenames collide."""

from __future__ import annotations

import json
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from cli.commands.setup_memory import cmd_memory_show
from src.agent.runtime import AgentRuntime
from src.agent.tools import ToolRegistry
from src.config.accessor import get_env_config
from src.kernel.contracts import LLMResponse, ToolCallRequest
from src.memory import persistent, search_index
from src.memory.persistent import PersistentMemory
from src.product.tool_policy import ToolPolicy
from src.tools.remember_tool import RememberTool


def remember(memory_dir: Path, **args: str) -> dict:
    tool = RememberTool(memory=PersistentMemory(memory_dir=memory_dir))
    return json.loads(tool.execute(**args))


@pytest.mark.parametrize(("hierarchy", "fts"), [("0", "0"), ("1", "0"), ("0", "1")])
def test_distinct_research_titles_survive_a_shared_slug(
    tmp_path, monkeypatch, capsys, request, hierarchy, fts
):
    monkeypatch.setenv("VT_MEMORY_HIERARCHY", hierarchy)
    monkeypatch.setenv("VT_MEMORY_FTS_INDEX", fts)
    if fts == "1":
        index_db = search_index.MemorySearchIndex(tmp_path / "index.db")
        request.addfinalizer(index_db.close)
        monkeypatch.setattr(search_index, "_shared_index", index_db)
    prefix = "US inflation model: quarterly CPI assumptions for portfolio stress tests"
    downside = f"{prefix} downside case"
    upside = f"{prefix} upside case"

    first = remember(
        tmp_path, action="save", title=downside, content="Deflation forecast"
    )
    second = remember(
        tmp_path, action="save", title=upside, content="Reflation forecast"
    )
    assert first["status"] == second["status"] == "ok"

    recalled = remember(tmp_path, action="recall", query="forecast")
    assert {item["title"]: item["content"] for item in recalled["memories"]} == {
        downside: "Deflation forecast",
        upside: "Reflation forecast",
    }

    original, alternate = Path(first["path"]), Path(second["path"])
    assert original != alternate
    assert original.parent == alternate.parent
    parent = tmp_path / "project" if hierarchy == "1" else tmp_path
    slug = "us_inflation_model__quarterly_cpi_assumptions_for_portfolio_stress_tests"
    filename = f"{slug[:60]}.md" if hierarchy == "1" else f"project_{slug[:60]}.md"
    assert original == parent / filename

    index = (tmp_path / "MEMORY.md").read_text(encoding="utf-8")
    for title, path, body in (
        (downside, original, "Deflation forecast"),
        (upside, alternate, "Reflation forecast"),
    ):
        assert f"[{title}]({path.relative_to(tmp_path).as_posix()})" in index
        assert cmd_memory_show(title, memory_dir=tmp_path) == 0
        assert body in capsys.readouterr().out

    renamed = remember(
        tmp_path, action="save", title=downside, content="Updated forecast"
    )
    assert renamed["path"] == str(original)
    assert "Updated forecast" in original.read_text(encoding="utf-8")
    assert remember(tmp_path, action="forget", title=downside)["status"] == "ok"

    revised = remember(
        tmp_path, action="save", title=upside, content="Revised forecast"
    )
    assert revised["path"] == str(alternate)
    assert not original.exists()
    assert [
        m["content"]
        for m in remember(tmp_path, action="recall", query="forecast")["memories"]
    ] == ["Revised forecast"]
    lines = (tmp_path / "MEMORY.md").read_text(encoding="utf-8").splitlines()
    assert lines == [
        f"- [{upside}]({alternate.relative_to(tmp_path).as_posix()}) — {upside}"
    ]


def test_agent_recall_keeps_punctuation_distinct_titles(tmp_path):
    memory = PersistentMemory(memory_dir=tmp_path / "memory")
    registry = ToolRegistry(policy=ToolPolicy.from_config(get_env_config()))
    registry.register(RememberTool(memory=memory))
    first_title, second_title = "Carry+Value", "Carry=Value"
    responses = [
        LLMResponse(
            tool_calls=[
                ToolCallRequest(
                    "first",
                    "remember",
                    {
                        "action": "save",
                        "title": first_title,
                        "content": "Basket forecast",
                    },
                ),
                ToolCallRequest(
                    "second",
                    "remember",
                    {
                        "action": "save",
                        "title": second_title,
                        "content": "Spread forecast",
                    },
                ),
            ]
        ),
        LLMResponse(
            tool_calls=[
                ToolCallRequest(
                    "recall", "remember", {"action": "recall", "query": "forecast"}
                ),
            ]
        ),
        LLMResponse(content="The forecasts are saved."),
    ]
    model = SimpleNamespace(
        model_name="offline", stream_chat=Mock(side_effect=responses)
    )
    agent = AgentRuntime(registry, model, persistent_memory=memory, max_iterations=4)
    agent.memory.run_dir = str(tmp_path)

    assert (
        agent.run("Save these separate research forecasts and check both.")["status"]
        == "success"
    )
    final_messages = model.stream_chat.call_args_list[-1].args[0]
    receipt = next(msg for msg in final_messages if msg.get("tool_call_id") == "recall")
    assert {
        item["title"]: item["content"]
        for item in json.loads(receipt["content"])["memories"]
    } == {
        first_title: "Basket forecast",
        second_title: "Spread forecast",
    }


def test_resaving_a_previously_overwritten_title_repairs_its_index_link(tmp_path):
    primary = tmp_path / "project_carry_value.md"
    primary.write_text(
        "---\nname: Carry=Value\ndescription: Carry=Value\ntype: project\n---\n\nSpread forecast",
        encoding="utf-8",
    )
    index = tmp_path / "MEMORY.md"
    index.write_text(
        "- [Carry+Value](project_carry_value.md) — Carry+Value\n"
        "- [Carry=Value](project_carry_value.md) — Carry=Value",
        encoding="utf-8",
    )

    receipt = remember(
        tmp_path, action="save", title="Carry+Value", content="Basket forecast"
    )

    assert "Spread forecast" in primary.read_text(encoding="utf-8")
    alternate = Path(receipt["path"]).name
    assert index.read_text(encoding="utf-8").splitlines() == [
        "- [Carry=Value](project_carry_value.md) — Carry=Value",
        f"- [Carry+Value]({alternate}) — Carry+Value",
    ]


def test_literal_legacy_title_can_be_updated_without_moving_it(tmp_path):
    primary = tmp_path / "project__cpi_.md"
    primary.write_text(
        "---\nname: [CPI]\ndescription: CPI outlook\ntype: project\n---\n\nOriginal forecast",
        encoding="utf-8",
    )

    update = remember(
        tmp_path, action="save", title="[CPI]", content="Updated forecast"
    )
    alternate = remember(
        tmp_path, action="save", title="(CPI)", content="Separate forecast"
    )

    assert update["path"] == str(primary)
    assert alternate["path"] != str(primary)
    assert "Updated forecast" in primary.read_text(encoding="utf-8")
    assert "Separate forecast" in Path(alternate["path"]).read_text(encoding="utf-8")


def test_save_can_retry_when_the_memory_store_is_busy(tmp_path, monkeypatch):
    first = remember(
        tmp_path, action="save", title="Carry+Value", content="Basket forecast"
    )
    with monkeypatch.context() as unavailable:
        unavailable.setattr(persistent, "memory_lock", lambda _: nullcontext(False))
        blocked = remember(
            tmp_path, action="save", title="Carry=Value", content="Spread forecast"
        )
    assert blocked == {"status": "error", "error": "Memory is busy. Retry the save."}
    assert "Basket forecast" in Path(first["path"]).read_text(encoding="utf-8")

    retried = remember(
        tmp_path, action="save", title="Carry=Value", content="Spread forecast"
    )
    assert retried["status"] == "ok"


@pytest.mark.parametrize("quote", ['"', "'"])
def test_quoted_legacy_title_is_updated_in_place(tmp_path, quote):
    primary = tmp_path / "project_quoted_cpi.md"
    primary.write_text(
        f"---\nname: {quote}Quoted CPI{quote}\ndescription: CPI outlook\ntype: project\n---\n\nOriginal forecast",
        encoding="utf-8",
    )
    assert PersistentMemory(memory_dir=tmp_path).find("Quoted CPI").path == primary

    update = remember(
        tmp_path, action="save", title="Quoted CPI", content="Updated forecast"
    )
    assert update["path"] == str(primary)
    recalled = remember(tmp_path, action="recall", query="forecast")
    assert [m["content"] for m in recalled["memories"]] == ["Updated forecast"]


def test_saving_a_title_with_literal_quotes_preserves_both_filenames(tmp_path):
    first = remember(
        tmp_path, action="save", title="Quoted CPI", content="Original forecast"
    )
    quoted = remember(
        tmp_path, action="save", title='"Quoted CPI"', content="Separate scenario"
    )
    updated = remember(
        tmp_path, action="save", title='"Quoted CPI"', content="Revised scenario"
    )
    assert Path(first["path"]).name == "project_quoted_cpi.md"
    assert Path(quoted["path"]).name == "project__quoted_cpi_.md"
    assert updated["path"] == quoted["path"]
    assert [
        m["content"]
        for m in remember(tmp_path, action="recall", query="forecast")["memories"]
    ] == ["Original forecast"]
    assert [
        m["content"]
        for m in remember(tmp_path, action="recall", query="scenario")["memories"]
    ] == ["Revised scenario"]


def test_resaving_legacy_partial_body_repairs_the_original_title(tmp_path):
    primary = tmp_path / "project_hedge_target.md"
    primary.write_bytes(
        b"---\nname: Hedge target\ndescription: Risk limits\ntype: project\n---\n\n"
        b"Record " + "风".encode("utf-8")[:1]
    )
    result = remember(
        tmp_path, action="save", title="Hedge target", content="Record 风险 limits."
    )
    assert result["path"] == str(primary)
    recalled = remember(tmp_path, action="recall", query="limits")
    assert [item["content"] for item in recalled["memories"]] == ["Record 风险 limits."]


@pytest.mark.parametrize("existing", [False, True], ids=["first-note", "replacement"])
def test_interrupted_note_write_is_safe_to_retry(tmp_path, monkeypatch, existing):
    monkeypatch.setenv("VT_MEMORY_QUALITY", "1")
    tool = RememberTool(PersistentMemory(memory_dir=tmp_path))
    request = {
        "action": "save",
        "title": "Hedge target",
        "content": "Record 风险 limits.",
    }
    primary = tmp_path / "project_hedge_target.md"
    index = tmp_path / "MEMORY.md"
    if existing:
        assert (
            json.loads(
                tool.execute(
                    action="save", title=request["title"], content="Original limits"
                )
            )["status"]
            == "ok"
        )

    prior_note = primary.read_bytes() if existing else None
    prior_index = index.read_bytes() if existing else None
    original_write = Path.write_text

    def interrupted_write(path, data, *args, **kwargs):
        if request["content"] in data:
            encoded = data.encode("utf-8")
            boundary = encoded.index("风".encode("utf-8")) + 1
            path.write_bytes(encoded[:boundary])
            raise OSError("Interrupted UTF-8 write")
        return original_write(path, data, *args, **kwargs)

    with monkeypatch.context() as fault:
        fault.setattr(Path, "write_text", interrupted_write)
        with pytest.raises(OSError, match="Interrupted UTF-8 write"):
            tool.execute(**request)

    assert (primary.read_bytes() if primary.exists() else None) == prior_note
    assert (index.read_bytes() if index.exists() else None) == prior_index
    assert list(tmp_path.glob("*.tmp")) == []

    result = json.loads(tool.execute(**request))
    assert result["status"] == "ok"
    assert result["path"] == str(primary)
    recalled = remember(tmp_path, action="recall", query="limits")
    assert [item["content"] for item in recalled["memories"]] == [request["content"]]


def test_interrupted_index_write_leaves_the_index_repairable(tmp_path, monkeypatch):
    tool = RememberTool(PersistentMemory(memory_dir=tmp_path))
    assert (
        json.loads(
            tool.execute(action="save", title="Base case", content="Base forecast")
        )["status"]
        == "ok"
    )
    index = tmp_path / "MEMORY.md"
    prior_index = index.read_bytes()
    request = {"action": "save", "title": "风险 scenario", "content": "Stress forecast"}
    original_write = Path.write_text

    def interrupted_write(path, data, *args, **kwargs):
        if data.startswith("- [") and request["title"] in data:
            encoded = data.encode("utf-8")
            boundary = encoded.index("风".encode("utf-8")) + 1
            path.write_bytes(encoded[:boundary])
            raise OSError("Interrupted index write")
        return original_write(path, data, *args, **kwargs)

    with monkeypatch.context() as fault:
        fault.setattr(Path, "write_text", interrupted_write)
        with pytest.raises(OSError, match="Interrupted index write"):
            tool.execute(**request)

    assert index.read_bytes() == prior_index
    assert list(tmp_path.glob("*.tmp")) == []
    assert remember(tmp_path, **request)["status"] == "ok"
    assert request["title"] in index.read_text(encoding="utf-8")
