"""User-visible identity and retry behavior for persistent memories."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from src.config import accessor
from src.memory.persistent import PersistentMemory
from src.tools.remember_tool import RememberTool


def use_tool(tmp_path: Path) -> RememberTool:
    return RememberTool(memory=PersistentMemory(memory_dir=tmp_path))


def remember(tool: RememberTool, **args: str) -> dict:
    return json.loads(tool.execute(**args))


@pytest.mark.parametrize("hierarchy", ["0", "1"])
def test_quality_guard_keeps_memory_categories_independent(
    tmp_path, monkeypatch, hierarchy
):
    monkeypatch.setenv("VT_MEMORY_HIERARCHY", hierarchy)
    monkeypatch.setenv("VT_MEMORY_QUALITY", "1")
    monkeypatch.setattr(accessor, "_instance", None)
    tool = use_tool(tmp_path)
    fields = {"action": "save", "title": "Hedge target", "content": "Limit beta to 0.5"}
    assert remember(tool, **fields, memory_type="user")["status"] == "ok"
    assert remember(tool, **fields, memory_type="project")["status"] == "ok"
    recalled = remember(use_tool(tmp_path), action="recall", query="beta")
    assert {item["type"] for item in recalled["memories"]} == {"user", "project"}


@pytest.mark.parametrize("hierarchy", ["0", "1"])
@pytest.mark.parametrize("intervening_write", ["replace", "forget", "other_store"])
def test_quality_guard_allows_restoring_active_memory(
    tmp_path, monkeypatch, intervening_write, hierarchy
):
    monkeypatch.setenv("VT_MEMORY_QUALITY", "1")
    monkeypatch.setattr(accessor, "_instance", None)
    tool = use_tool(tmp_path)
    monkeypatch.setenv("VT_MEMORY_HIERARCHY", hierarchy)
    monkeypatch.setattr(accessor, "_instance", None)
    title = "Hedge target"
    original = "Limit beta to 0.5"
    assert (
        remember(tool, action="save", title=title, content=original)["status"] == "ok"
    )
    if intervening_write in {"replace", "other_store"}:
        writer = use_tool(tmp_path) if intervening_write == "other_store" else tool
        assert (
            remember(writer, action="save", title=title, content="Limit beta to 0.7")[
                "status"
            ]
            == "ok"
        )
    else:
        assert remember(tool, action="forget", title=title)["status"] == "ok"

    assert (
        remember(tool, action="save", title=title, content=original)["status"] == "ok"
    )

    recalled = remember(use_tool(tmp_path), action="recall", query="beta")
    assert [item["content"] for item in recalled["memories"]] == [original]


def test_quality_guard_still_skips_repeated_save_after_recall(tmp_path, monkeypatch):
    monkeypatch.setenv("VT_MEMORY_QUALITY", "1")
    monkeypatch.setattr(accessor, "_instance", None)
    tool = use_tool(tmp_path)
    fields = {"action": "save", "title": "Hedge target", "content": "Limit beta to 0.5"}
    first = remember(tool, **fields)
    assert first["status"] == "ok"
    assert remember(tool, action="recall", query="beta")["count"] == 1
    path = Path(first["path"])
    after_recall = path.read_bytes()
    assert remember(tool, **fields)["status"] == "skipped"
    assert path.read_bytes() == after_recall


def test_quality_save_registers_public_duplicate_only_after_success(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("VT_MEMORY_QUALITY", "1")
    monkeypatch.setattr(accessor, "_instance", None)
    memory = PersistentMemory(memory_dir=tmp_path)
    name, description, content = "Hedge target", "Risk policy", "Limit beta to 0.5"
    assert memory.add(name, content, description=description) is not None
    assert memory.is_duplicate(name, description, content) is True

    failed_name = "Alternate hedge target"
    with patch.object(memory, "_update_index", side_effect=OSError("disk full")):
        with pytest.raises(OSError, match="disk full"):
            memory.add(failed_name, content, description=description)
    assert memory.is_duplicate(failed_name, description, content) is False


def test_save_repairs_incomplete_utf8_from_an_interrupted_write(tmp_path, monkeypatch):
    monkeypatch.setenv("VT_MEMORY_QUALITY", "1")
    monkeypatch.setenv("VT_MEMORY_HIERARCHY", "0")
    monkeypatch.setattr(accessor, "_instance", None)
    # A previous save reached the body before exhausting disk space in the
    # middle of a multibyte character. Its intact header still names the note.
    target = tmp_path / "project_hedge_target.md"
    target.write_bytes(
        b"---\nname: Hedge target\ndescription: Hedge target\ntype: project\n---\n\nRecord "
        + "风".encode("utf-8")[:1]
    )
    tool = use_tool(tmp_path)
    content = "Record 风险 limits."
    result = remember(tool, action="save", title="Hedge target", content=content)
    assert result["status"] == "ok", result
    assert Path(result["path"]) == target
    recalled = remember(use_tool(tmp_path), action="recall", query="limits")
    assert [item["content"] for item in recalled["memories"]] == [content]
