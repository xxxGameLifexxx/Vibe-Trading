"""Regression coverage for L1 budget checks around ineligible tool results."""

from src.session.compaction_ops import _cleared_text, _microcompact
from src.session.context_budget import estimate_tokens


def _tool_result(name, content):
    return {"role": "tool", "name": name, "tool_call_id": name, "content": content}


def test_measure_only_eligible_results_and_stop_at_exact_budget() -> None:
    """Skipped results need no estimate and the next eligible result survives."""
    messages = [
        _tool_result("cleared", _cleared_text(4_000)),
        _tool_result("short", "ok"),
        _tool_result("structured", [{"type": "text", "text": "quoted result"}]),
        _tool_result("pending", "尚未读取" * 250),
        _tool_result("oldest", "历史日线" * 300),
        _tool_result("next", "more bars " * 200),
        *[_tool_result(f"recent_{i}", "new bars " * 200) for i in range(3)],
    ]
    expected = [dict(message) for message in messages]
    expected[4]["content"] = _cleared_text(len(messages[4]["content"]))
    target = estimate_tokens(expected)
    before = estimate_tokens(messages)
    estimates = []

    def measure(current: list) -> int:
        estimate = estimate_tokens(current)
        estimates.append(estimate)
        return estimate

    assert before > target
    assert _microcompact(
        messages,
        target_tokens=target,
        measure=measure,
        preserve_tool_call_ids={"pending"},
    ) == ["oldest"]
    assert messages == expected
    assert estimates == [before, target]


def test_no_estimate_when_every_old_result_is_ineligible() -> None:
    """A cleared prefix and protected evidence cannot change the budget."""
    messages = [
        _tool_result("cleared", _cleared_text(4_000)),
        _tool_result("protected", "saved bars " * 200),
        *[_tool_result(f"recent_{i}", "new bars " * 200) for i in range(3)],
    ]
    original = [dict(message) for message in messages]

    def measure(_messages: list) -> int:
        raise AssertionError("No candidate can be cleared")

    assert (
        _microcompact(
            messages,
            target_tokens=1,
            measure=measure,
            preserve_tool_call_ids={"protected"},
        )
        == []
    )
    assert messages == original
