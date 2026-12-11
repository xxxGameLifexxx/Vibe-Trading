"""Measure recall after repeated same-title writes through RememberTool."""

from __future__ import annotations

import itertools
import json
import math
import os
import sqlite3
import statistics
import time
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import patch


if TYPE_CHECKING:
    from src.memory.search_index import MemoryMatch, MemorySearchIndex


TITLE = "Weekly momentum rebalance"
QUERY = "momentum rebalance"
LATEST = (
    "Current revision. The weekly momentum rebalance uses a trailing moving average "
    "and a fixed risk cap. Document each threshold update and review the decision at the next rebalance."
)
REPEATS = 120


def main() -> None:
    """Run the benchmark with a temporary runtime root and isolated environment."""
    with TemporaryDirectory(prefix="vt-memory-revision-benchmark-") as temp_dir:
        root = Path(temp_dir)
        with patch.dict(os.environ, {"VIBE_TRADING_HOME": temp_dir}, clear=True):
            run(root)


def run(root: Path) -> None:
    """Measure repeated saves and compare recalls against a fresh FTS index."""
    from pytest_socket import disable_socket

    disable_socket()
    from src.config import accessor
    from src.memory import persistent, search_index
    from src.tools.remember_tool import RememberTool

    memory_config = SimpleNamespace(
        fts_index_enabled=True,
        hierarchy_enabled=False,
        links_enabled=False,
        decay_enabled=False,
        quality_enabled=False,
    )

    class CountingIndex(search_index.MemorySearchIndex):
        """Record the candidate limit of each real SQLite search."""

        def __init__(self, path: Path) -> None:
            """Open the temporary index and initialize its search trace."""
            self.limits: list[int] = []
            super().__init__(path)

        def search(self, query: str, max_results: int = 5) -> list[MemoryMatch]:
            """Log the search limit and delegate to the production index."""
            self.limits.append(max_results)
            return super().search(query, max_results)

    for revisions in (10, 100, 1000):
        clock_steps = itertools.count()
        clock = SimpleNamespace(
            time=lambda: 1_800_000_000 + next(clock_steps) / 1000,
            strftime=time.strftime,
            gmtime=time.gmtime,
            monotonic=time.monotonic,
            sleep=time.sleep,
        )
        directory = root / str(revisions)
        active = CountingIndex(directory / "writes.sqlite3")
        fresh = CountingIndex(directory / "fresh.sqlite3")
        assert active._fts_available and fresh._fts_available
        try:
            index = active
            with (
                patch.object(
                    accessor,
                    "get_env_config",
                    return_value=SimpleNamespace(memory=memory_config),
                ),
                patch.object(
                    search_index, "get_shared_index", side_effect=lambda: index
                ),
                patch.object(persistent, "_time", clock),
            ):
                memory = persistent.PersistentMemory(directory / "memory")
                tool = RememberTool(memory=memory)
                for revision in range(revisions):
                    body = (
                        LATEST
                        if revision == revisions - 1
                        else f"Revision {revision:04d}. {LATEST}"
                    )
                    outcome = json.loads(
                        tool.execute(action="save", title=TITLE, content=body)
                    )
                    assert outcome["status"] == "ok", outcome
                entries = memory.list_entries()
                assert len(entries) == 1 and entries[0].body.strip() == LATEST
                fresh.rebuild_all(
                    [
                        (
                            entry.id,
                            entry.title,
                            entry.description,
                            " ".join(entry.keywords),
                            entry.body,
                        )
                        for entry in entries
                    ]
                )

                expected = {
                    "status": "ok",
                    "count": 1,
                    "memories": [
                        {"title": TITLE, "type": "project", "content": entries[0].body}
                    ],
                }

                def recall(target: CountingIndex) -> tuple[float, tuple[int, ...]]:
                    """Time a recall against the selected index and check its result."""
                    nonlocal index
                    index = target
                    index.limits.clear()
                    started = time.perf_counter_ns()
                    result = tool.execute(action="recall", query=QUERY)
                    elapsed_ms = (time.perf_counter_ns() - started) / 1_000_000
                    assert json.loads(result) == expected
                    return elapsed_ms, tuple(index.limits)

                for target in (active, fresh):
                    for _ in range(6):
                        recall(target)
                elapsed: dict[CountingIndex, list[float]] = {active: [], fresh: []}
                search_limits: dict[CountingIndex, set[tuple[int, ...]]] = {
                    active: set(),
                    fresh: set(),
                }
                for iteration in range(REPEATS):
                    order = (active, fresh) if iteration % 2 == 0 else (fresh, active)
                    for target in order:
                        latency, limits = recall(target)
                        elapsed[target].append(latency)
                        search_limits[target].add(limits)

                print(
                    json.dumps(
                        {
                            "revisions": revisions,
                            "live_files": len(entries),
                            "recall_results_identical": True,
                            "writes_index": measurements(
                                active, elapsed[active], search_limits[active]
                            ),
                            "fresh_index": measurements(
                                fresh, elapsed[fresh], search_limits[fresh]
                            ),
                        }
                    ),
                    flush=True,
                )
        finally:
            active.close()
            fresh.close()


def measurements(
    index: MemorySearchIndex,
    elapsed: list[float],
    search_limits: set[tuple[int, ...]],
) -> dict[str, int | float | list[int] | list[tuple[int, ...]]]:
    """Report allocated SQLite bytes, search limits, and recall timings."""
    with closing(sqlite3.connect(index.db_path)) as db:
        rows = db.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
        pages = db.execute("PRAGMA page_count").fetchone()[0]
        page_size = db.execute("PRAGMA page_size").fetchone()[0]
    samples = sorted(elapsed)
    return {
        "rows": rows,
        "logical_database_bytes": pages * page_size,
        "search_limits": sorted(search_limits),
        "search_calls": sorted({len(limits) for limits in search_limits}),
        "median_ms": round(statistics.median(samples), 4),
        "p95_ms": round(samples[math.ceil(0.95 * len(samples)) - 1], 4),
    }


if __name__ == "__main__":
    main()
