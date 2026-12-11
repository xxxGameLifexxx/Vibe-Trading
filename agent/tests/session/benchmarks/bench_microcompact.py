"""Offline fixture and timings for the production L1 budget path."""

from __future__ import annotations

import copy
import json
import os
import statistics
from pathlib import Path
from time import perf_counter_ns
from types import SimpleNamespace
from typing import Any, NoReturn

from src.config.limits import TOOL_RESULT_LIMIT
from src.product.tool_replay import ToolReplay
from src.session.compaction import ContextCompactor
from src.session.compaction_ops import KEEP_RECENT, _cleared_text, _is_cleared
from src.session.context_budget import estimate_tokens

TOOL = "offline_bars"
SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": TOOL,
            "parameters": {
                "type": "object",
                "properties": {"symbol": {"type": "string"}},
                "required": ["symbol"],
            },
        },
    }
]
FIXTURE_SESSIONS = (
    # Label, model window, full results, previously cleared results, language.
    ("headroom", 128_000, 28, 0, "ascii"),
    ("first-burst", 128_000, 48, 0, "ascii"),
    ("first-burst-mixed", 128_000, 48, 0, "mixed"),
    ("continued", 128_000, 39, 75, "ascii"),
    ("continued-mixed", 128_000, 38, 75, "mixed"),
    ("continued-default-cap", 272_000, 78, 75, "ascii"),
)


def payload(index: int, language: str) -> str:
    """Return a fixed synthetic OHLCV window in a tool-result-sized envelope."""
    note = (
        "Offline fixture with no external market source."
        if language == "ascii"
        else "合成日线，仅用于离线测试。"
    )
    data = [
        [
            f"2025-{row // 28 + 1:02d}-{row % 28 + 1:02d}",
            100 + index + row,
            101 + index + row,
            99 + index + row,
            100.5 + index + row,
            10_000 + row * 13,
        ]
        for row in range(165)
    ]
    result = json.dumps(
        {
            "ok": True,
            "symbol": f"TEST{index:03}.US",
            "columns": ["date", "open", "high", "low", "close", "volume"],
            "rows": data,
            "note": note,
        },
        ensure_ascii=False,
    )
    assert 6_000 < len(result) <= TOOL_RESULT_LIMIT
    return result


class Trace:
    def __init__(self) -> None:
        self.events = []

    def write(self, event: dict) -> None:
        self.events.append(event)


class LayerSink:
    def __init__(self) -> None:
        self.layers = []

    def compaction_layer(self, layer: int, messages: list) -> None:
        self.layers.append((layer, messages))


def unexpected_summary(*args: Any, **kwargs: Any) -> NoReturn:
    raise AssertionError("L1-only fixture unexpectedly requested an L3 summary")


def fixture(
    result_count: int, prior_count: int, language: str
) -> tuple[list[dict[str, Any]], dict[str, str], dict[str, str]]:
    """Build paired calls plus a short distance between prior and newly visible results."""
    system = "Research system instructions. " * 400
    messages = [
        {"role": "system", "content": system},
        {
            "role": "user",
            "content": "Compare daily price ranges across this synthetic universe.",
        },
    ]
    call_args = {}
    raw = {}
    for index in range(result_count + prior_count):
        call_id = f"offline-{index:03}"
        arguments = json.dumps({"symbol": f"TEST{index:03}.US"})
        call_args[call_id] = arguments
        raw[call_id] = payload(index, language)
        messages.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {"name": TOOL, "arguments": arguments},
                    }
                ],
            }
        )
        messages.append(
            {
                "role": "tool",
                "content": (
                    raw[call_id]
                    if index >= prior_count
                    else _cleared_text(len(raw[call_id]))
                ),
                "tool_call_id": call_id,
                "name": TOOL,
            }
        )
    return messages, call_args, raw


def run_once(
    run_dir: Path,
    template: list[dict[str, Any]],
    call_args: dict[str, str],
    raw: dict[str, str],
    *,
    instrument: bool,
) -> dict[str, int]:
    messages = copy.deepcopy(template)
    trace = Trace()
    layer_sink = LayerSink()
    replay = ToolReplay(
        SimpleNamespace(registry={TOOL: SimpleNamespace(is_readonly=True)})
    )
    for message in messages[3::2]:
        call_id = message["tool_call_id"]
        key = (TOOL, call_args[call_id])
        replay.record_success(call_id, key)
        replay._readonly_replay_cache[key] = raw[call_id]
        if _is_cleared(message["content"]):
            replay._called_ok.discard(key)
    old_full = [m for m in messages[3::2] if not _is_cleared(m["content"])]
    protected_id = old_full[0]["tool_call_id"]
    replay._readonly_replay_visibility_pending.add(protected_id)

    compactor = ContextCompactor(
        llm=SimpleNamespace(model_name="offline", chat=unexpected_summary),
        provider="offline",
        conversation=SimpleNamespace(thread=layer_sink),
        replay=replay,
        state_summary=lambda: "",
        should_stop=lambda: False,
        record_usage=unexpected_summary,
        verification_ledger=unexpected_summary,
        timeout_seconds=lambda: 1,
        threshold_override=lambda: None,
        hook=lambda *_: None,
        emit=lambda *_: None,
    )
    compactor.update_tool_schemas(SCHEMAS)
    schema_tokens = compactor.tool_schema_tokens
    compactor.observe_request(
        {"input_tokens": estimate_tokens(messages[:2]) + schema_tokens},
        messages[:2],
        SCHEMAS,
    )
    anchor_messages = messages[:-2]
    compactor.observe_request(
        {"input_tokens": estimate_tokens(anchor_messages) + schema_tokens + 137},
        anchor_messages,
        SCHEMAS,
    )
    before = compactor._prompt_tokens(messages)
    budget = compactor._context_budget(messages)
    measurement_ns = 0
    phase_ns = 0
    meter_durations = []

    if instrument:
        estimate = compactor.context_meter._estimate
        prune = compactor._microcompact_and_unblock

        def timing_estimate(data: Any) -> int:
            nonlocal measurement_ns
            start = perf_counter_ns()
            count = estimate(data)
            duration = perf_counter_ns() - start
            measurement_ns += duration
            meter_durations.append(duration)
            return count

        def phase(*args: Any, **kwargs: Any) -> list[str]:
            nonlocal phase_ns
            start = perf_counter_ns()
            result = prune(*args, **kwargs)
            phase_ns += perf_counter_ns() - start
            return result

        compactor.context_meter._estimate = timing_estimate
        compactor._microcompact_and_unblock = phase

    start = perf_counter_ns()
    compactor.compact_if_needed(messages, run_dir, trace, 4, 4, session_id="offline")
    wall = perf_counter_ns() - start
    measured_calls = len(meter_durations)
    estimator_wall = measurement_ns
    after = compactor._prompt_tokens(messages)
    cleared_now = [m["tool_call_id"] for m in old_full if _is_cleared(m["content"])]
    if before > budget.micro_at:
        assert 0 < len(cleared_now) < len(old_full) - KEEP_RECENT - 1
        assert after <= budget.micro_at
        last = next(m for m in old_full if m["tool_call_id"] == cleared_now[-1])
        marker = last["content"]
        last["content"] = raw[cleared_now[-1]]
        assert compactor._prompt_tokens(messages) > budget.micro_at
        last["content"] = marker
        assert layer_sink.layers == [
            (1, [m for m in old_full if m["tool_call_id"] in cleared_now])
        ]
        assert replay._readonly_replay_ready == {
            (TOOL, call_args[cid]) for cid in cleared_now
        }
        assert [event["type"] for event in trace.events] == ["microcompact_cleared"]
        assert [
            m["tool_call_id"] for m in old_full[1 : 1 + len(cleared_now)]
        ] == cleared_now
    else:
        assert not layer_sink.layers and not trace.events and not cleared_now
    assert old_full[0]["content"] == raw[protected_id]
    assert all(not _is_cleared(m["content"]) for m in old_full[-KEEP_RECENT:])
    # L1 sees the already-cleared prefix and a protected first full result
    # before it can mutate anything. The leading full scan is the outer guard.
    skipped_candidates = len(messages[3::2]) - len(old_full) + 1 if cleared_now else 0
    expected_without_skipped = len(cleared_now) + 3 if cleared_now else 1
    skipped_calls = measured_calls - expected_without_skipped if instrument else 0
    assert skipped_calls in (0, skipped_candidates)
    return {
        "wall_ns": wall,
        "skipped_estimator_ns": sum(meter_durations[1 : 1 + skipped_calls]),
        "skipped_estimate_calls": skipped_calls,
        "estimator_ns": estimator_wall,
        "l1_ns": phase_ns,
        "estimate_calls": measured_calls,
        "cleared_count": len(cleared_now),
        "before_tokens": before,
        "after_tokens": after,
        "micro_at": budget.micro_at,
        "total_budget": budget.total,
    }


def main() -> None:
    for name, window, result_count, prior_count, language in FIXTURE_SESSIONS:
        os.environ["VIBE_TRADING_CONTEXT_WINDOW"] = str(window)
        from src.config.accessor import reset_env_config

        reset_env_config()
        messages, call_args, raw = fixture(result_count, prior_count, language)
        run_dir = Path.cwd()
        run_once(run_dir, messages, call_args, raw, instrument=False)
        bare = []
        timed = []
        for _ in range(15):
            bare.append(run_once(run_dir, messages, call_args, raw, instrument=False))
            timed.append(run_once(run_dir, messages, call_args, raw, instrument=True))
        invariant = {
            key: value for key, value in timed[0].items() if not key.endswith("_ns")
        }
        assert all({k: row[k] for k in invariant} == invariant for row in timed)
        print(
            json.dumps(
                {
                    "case": name,
                    "window": window,
                    "results": result_count,
                    "prior_cleared": prior_count,
                    "payload_chars": [
                        min(map(len, raw.values())),
                        max(map(len, raw.values())),
                    ],
                    **invariant,
                    "wall_ms": [round(row["wall_ns"] / 1e6, 3) for row in bare],
                    "wall_median_ms": round(
                        statistics.median(r["wall_ns"] for r in bare) / 1e6, 3
                    ),
                    "instrumented_median_ms": {
                        key.removesuffix("_ns"): round(
                            statistics.median(r[key] for r in timed) / 1e6, 3
                        )
                        for key in (
                            "wall_ns",
                            "estimator_ns",
                            "l1_ns",
                            "skipped_estimator_ns",
                        )
                    },
                }
            )
        )


if __name__ == "__main__":
    main()
