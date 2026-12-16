"""Stage profiler: wall time and call counts per named, nested stage, plus event counters.

Code marks its stages with the module-level context manager::

    from e2edro import profiling

    with profiling.stage("train"):
        with profiling.stage("forward"):
            ...

Stages nest, and a stage is recorded under its path ("train/forward"). Times are inclusive: a
stage's time includes its children's. Counters record events rather than time, e.g. how many
samples fell back to the generic backward pass (profiling.count("layer/fallback_samples", n)).

Work done in other processes is profiled with capture(), which records into a fresh timer for
the duration of a task; the parent merges the returned timer into its current stage with
merge(). Serial and parallel runs therefore produce the same tree. In a parallel run, a stage
that wraps the parallel call (e.g. "cv") measures wall time in the parent, while the merged
worker stages beneath it (e.g. "cv/fold") add up the time of all workers, so a child can exceed
its parent; their ratio is the effective parallelism.

The overhead is one perf_counter call per stage entry and exit (microseconds), negligible next to
the millisecond-scale solves being timed.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field

import pandas as pd

SEP = "/"


@dataclass
class StageTimer:
    """Accumulated wall time, call counts and event counters per stage path.

    Args:
        seconds: Total wall time per stage path.
        calls: Number of entries per stage path.
        counters: Event counts per counter path.
    """

    seconds: dict[str, float] = field(default_factory=dict)
    calls: dict[str, int] = field(default_factory=dict)
    counters: dict[str, int] = field(default_factory=dict)
    _stack: list[str] = field(default_factory=list, repr=False)

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        """Time the enclosed block as stage name, nested under the currently open stages."""
        path = SEP.join([*self._stack, name])
        self._stack.append(name)
        start = time.perf_counter()
        try:
            yield
        finally:
            elapsed = time.perf_counter() - start
            self._stack.pop()
            self.seconds[path] = self.seconds.get(path, 0.0) + elapsed
            self.calls[path] = self.calls.get(path, 0) + 1

    def count(self, name: str, n: int = 1) -> None:
        """Add n to counter name, nested under the currently open stages."""
        path = SEP.join([*self._stack, name])
        self.counters[path] = self.counters.get(path, 0) + int(n)

    def merge(self, other: StageTimer) -> None:
        """Add another timer's records, nested under the currently open stages."""
        prefix = SEP.join(self._stack)

        def key(path: str) -> str:
            return f"{prefix}{SEP}{path}" if prefix else path

        for path, seconds in other.seconds.items():
            self.seconds[key(path)] = self.seconds.get(key(path), 0.0) + seconds
        for path, calls in other.calls.items():
            self.calls[key(path)] = self.calls.get(key(path), 0) + calls
        for path, n in other.counters.items():
            self.counters[key(path)] = self.counters.get(key(path), 0) + n

    def to_frame(self) -> pd.DataFrame:
        """One row per stage: path, depth, seconds, calls and mean milliseconds per call.

        Rows are in tree order (each stage directly after its parent), with the share of the
        parent's time when the parent was measured in the same process sequence.
        """
        rows = []
        for path in sorted(self.seconds, key=lambda p: p.split(SEP)):
            seconds, calls = self.seconds[path], self.calls.get(path, 0)
            parent = path.rpartition(SEP)[0]
            rows.append(
                {
                    "stage": path,
                    "depth": path.count(SEP),
                    "seconds": seconds,
                    "calls": calls,
                    "mean_ms": 1e3 * seconds / calls if calls else float("nan"),
                    "share_of_parent": (
                        seconds / self.seconds[parent] if parent in self.seconds else float("nan")
                    ),
                }
            )
        return pd.DataFrame(
            rows, columns=["stage", "depth", "seconds", "calls", "mean_ms", "share_of_parent"]
        )

    @classmethod
    def from_frame(cls, frame: pd.DataFrame, counters: dict[str, int] | None = None) -> StageTimer:
        """Rebuild a timer from to_frame() output (and its counters)."""
        return cls(
            seconds=dict(zip(frame["stage"], frame["seconds"].astype(float), strict=True)),
            calls=dict(zip(frame["stage"], frame["calls"].astype(int), strict=True)),
            counters=dict(counters or {}),
        )


_current = StageTimer()


def current() -> StageTimer:
    """The timer that stage(), count() and merge() record into."""
    return _current


@contextmanager
def stage(name: str) -> Iterator[None]:
    """Time the enclosed block as a stage of the current timer."""
    with _current.stage(name):
        yield


def count(name: str, n: int = 1) -> None:
    """Add n to a counter of the current timer."""
    _current.count(name, n)


def merge(other: StageTimer) -> None:
    """Merge a timer (e.g. returned by a worker process) into the current timer."""
    _current.merge(other)


@contextmanager
def capture() -> Iterator[StageTimer]:
    """Record into a fresh timer for the enclosed block, then restore the previous one.

    Yields:
        The fresh timer (complete once the block exits).
    """
    global _current
    previous, _current = _current, StageTimer()
    try:
        yield _current
    finally:
        _current = previous
