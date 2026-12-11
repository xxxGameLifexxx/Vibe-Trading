"""Offline regression for preserving a generated handoff under layer-2 pressure."""

import asyncio
from pathlib import Path

import pytest

from src.agent.tools import ToolRegistry
from src.config.accessor import get_env_config, reset_env_config
from src.kernel.contracts import LLMResponse
from src.product.tool_policy import ToolPolicy
from src.session.compaction_ops import (
    COLLAPSE_PRESERVE_RECENT,
    COLLAPSE_TEXT_MIN,
    _context_collapse,
)
from src.session.context_budget import CompactionBudget, estimate_tokens
from src.session.replay import replay
from tests.test_session_conversation_kernel import (
    _PolicyLLM,
    _send,
    _service,
    _turn_items,
)


@pytest.mark.parametrize(
    "header",
    [
        "[Conversation compressed — handoff summary. Transcript: run/trace.jsonl]",
        "[Conversation compressed — handoff summary]",
    ],
    ids=["legacy", "current"],
)
def test_context_collapse_preserves_handoff_titles(header: str) -> None:
    long_text = "first " + ("x" * (COLLAPSE_TEXT_MIN + 500)) + " last"
    handoff = f"{header}\n\n{long_text}"
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": handoff},
        {"role": "user", "content": long_text},
    ]
    messages.extend(
        {"role": "user", "content": "recent"} for _ in range(COLLAPSE_PRESERVE_RECENT)
    )

    _context_collapse(messages)

    collapsed = messages[2]["content"]
    assert collapsed.startswith("first ")
    assert collapsed.endswith(" last")
    assert "chars collapsed]" in collapsed
    assert messages[1]["content"] == handoff


def test_follow_up_keeps_generated_handoff_under_context_pressure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Run ordinary turns and compare the low-pressure and high-pressure requests."""
    evidence = "results/offline-cashflow.json | USD thousands | period 2025-09-30"
    handoff_header = "[Conversation compressed — handoff summary]"
    follow_up = "Please recall the artifact path, units, and period."
    summary = "Earlier research notes. " + "a" * 1_400 + evidence + "b" * 1_400

    class SummaryModel(_PolicyLLM):
        def chat(self, messages, **kwargs):
            self.summary_prompts.append(messages[-1]["content"])
            return LLMResponse(content=summary)

    def answer(_llm, messages, _tools, _on_text):
        content = [str(message.get("content", "")) for message in messages]
        if follow_up in content[-1]:
            return LLMResponse(
                content=(
                    evidence
                    if any(evidence in item for item in content[:-1])
                    else "The evidence reference is unavailable."
                )
            )
        return LLMResponse(content="Recorded.")

    def registry() -> ToolRegistry:
        return ToolRegistry(policy=ToolPolicy.from_config(get_env_config()))

    def set_cap(cap: int) -> None:
        monkeypatch.setenv("VIBE_TRADING_CONTEXT_MAX_TOKENS", str(cap))
        reset_env_config()

    llm = SummaryModel(answer)
    service = _service(tmp_path, monkeypatch, registry, llm)

    async def scenario() -> None:
        sid = service.create_session(title="Offline handoff").session_id
        await _send(service, sid, "Save this evidence reference for later: " + evidence)
        for number in range(6):
            await _send(service, sid, f"Keep unrelated context note {number}.")

        static = estimate_tokens(llm.requests[-1]["messages"][:1])
        set_cap(static + 8_000)
        await _send(
            service, sid, "Preserve historical research context. " + "甲" * 11_000
        )

        assert len(llm.summary_prompts) == 1
        assert evidence in llm.summary_prompts[0]

        # Control: verify that real durable replay surfaces only the generated handoff.
        set_cap(64_000)
        await _send(service, sid, "Keep one more unrelated context note.")
        thread = service.store.thread_log(sid)
        control = llm.requests[-1]["messages"]
        handoff = [
            m["content"] for m in control if m["content"].startswith(handoff_header)
        ]
        assert len(handoff) == 1 and evidence in handoff[0]
        assert not any(
            evidence in m["content"] for m in control[1:] if m["content"] != handoff[0]
        )

        for number in range(2):
            await _send(service, sid, f"Keep a later unrelated context note {number}.")

        before = replay(thread.read())
        padding = "乙" * 4_000
        estimated_before_collapse = (
            estimate_tokens(
                [control[0], *before, {"role": "user", "content": follow_up + padding}]
            )
            + 200  # margin for the runtime's volatile <agent-state> wrapper
        )
        max_tokens = estimated_before_collapse + 600
        set_cap(max_tokens)
        attempt = await _send(service, sid, follow_up + padding)
        request = llm.requests[-1]
        stressed = request["messages"]
        items = _turn_items(service, sid, attempt)
        user = next(item.get("llm_content") for item in items if item.type == "user")
        schema_tokens = estimate_tokens(request["tools"]) if request["tools"] else 0
        before_tokens = estimate_tokens(
            [stressed[0], *before, {"role": "user", "content": user}]
        )
        budget = CompactionBudget(
            window=128_000,
            source="offline test",
            max_tokens=max_tokens,
            static_tokens=estimate_tokens(stressed[:1]) + schema_tokens,
        )
        assert budget.collapse_at < before_tokens + schema_tokens < budget.compact_at
        assert (
            len(llm.summary_prompts) == 1
        ), "follow-up should invoke no layer-3 summarizer"
        assert any(
            item.type == "compaction" and item.get("layer") == 2 for item in items
        )
        replayed_handoff = next(
            m["content"] for m in stressed if m["content"].startswith(handoff_header)
        )
        answer_content = service.store.get_messages(sid)[-1].content
        print(
            f"before={before_tokens + schema_tokens} L2={budget.collapse_at} "
            f"L3={budget.compact_at} original_handoff_chars={len(handoff[0])} "
            f"sent_handoff_chars={len(replayed_handoff)} reply={answer_content!r}"
        )
        assert (
            evidence in replayed_handoff
        ), "layer 2 discarded the quoted evidence reference"
        assert answer_content == evidence

    asyncio.run(scenario())
