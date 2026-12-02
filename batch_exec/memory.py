"""Deterministic working-set accounting for the two execution modes.

The point of this module is to make the memory difference between lockstep
(simultaneous) execution and forked execution *observable and testable*
without depending on an external profiler.  The engine calls the ledger at
the same places where it actually retains data.

Estimates use ``sys.getsizeof`` for scalars/strings and fixed overheads for
container shells.  They are approximations of CPython memory, not promises,
but they are deterministic for a given run and mode-independent for the same
value, which is what the comparison needs.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass

# Fixed per-query bookkeeping: state object, accumulator, counters, spec ref.
QUERY_STATE_BYTES = 320
# Fixed per-materialized-row shell (snapshot record, index, validity flag).
SNAPSHOT_ROW_OVERHEAD = 40


def estimate_value_bytes(value: object) -> int:
    if value is None:
        return 8
    if isinstance(value, bool):
        return 28
    if isinstance(value, (int, float)):
        return 28
    if isinstance(value, str):
        return sys.getsizeof(value)
    if isinstance(value, (list, tuple)):
        return 56 + sum(estimate_value_bytes(v) for v in value)
    if isinstance(value, dict):
        return 184 + sum(
            estimate_value_bytes(k) + estimate_value_bytes(v) for k, v in value.items()
        )
    return sys.getsizeof(value)


def estimate_row_bytes(raw: object, parsed: dict | None = None, raw_repr: str | None = None) -> int:
    total = estimate_value_bytes(raw)
    if parsed is not None:
        total += estimate_value_bytes(parsed)
    if raw_repr is not None:
        total += sys.getsizeof(raw_repr)
    return total


@dataclass(frozen=True)
class MemoryReport:
    """Peak working set attributable to the batch, in estimated bytes."""

    mode: str
    peak_bytes: int
    snapshot_bytes: int
    output_bytes: int
    accumulator_bytes: int
    rows_retained: int
    streaming: bool
    atomic_scan: bool

    def as_dict(self) -> dict:
        return {
            "mode": self.mode,
            "peak_bytes": self.peak_bytes,
            "snapshot_bytes": self.snapshot_bytes,
            "output_bytes": self.output_bytes,
            "accumulator_bytes": self.accumulator_bytes,
            "rows_retained": self.rows_retained,
            "streaming": self.streaming,
            "atomic_scan": self.atomic_scan,
        }


class MemoryLedger:
    """Tracks retained bytes; ``peak`` is the maximum of current + accumulators."""

    def __init__(self, mode: str, n_queries: int) -> None:
        self.mode = mode
        self.accumulator_bytes = QUERY_STATE_BYTES * max(n_queries, 0)
        self.current = 0
        self.snapshot = 0
        self.snapshot_peak = 0
        self.output = 0
        self.rows_retained = 0
        self._peak = self.accumulator_bytes

    def _recompute(self, extra: int = 0) -> None:
        self._peak = max(self._peak, self.current + self.accumulator_bytes + extra)

    def transient_row(self, nbytes: int, extra_retained: int = 0) -> None:
        """A row that is alive only for this iteration (lockstep mode)."""
        self._recompute(extra=nbytes + extra_retained)

    def materialize_row(self, nbytes: int, extra_retained: int = 0) -> None:
        """A row retained in the forked snapshot."""
        self.current += nbytes
        self.snapshot += nbytes
        if self.snapshot > self.snapshot_peak:
            self.snapshot_peak = self.snapshot
        self.rows_retained += 1
        self._recompute(extra=extra_retained)

    def retain_output(self, nbytes: int) -> None:
        """Rows a query keeps as its own result (both modes)."""
        self.current += nbytes
        self.output += nbytes
        self._recompute()

    def release_snapshot(self) -> None:
        self.current -= self.snapshot
        self.snapshot = 0
        self.rows_retained = 0

    @property
    def peak_bytes(self) -> int:
        return self._peak

    def report(self) -> MemoryReport:
        return MemoryReport(
            mode=self.mode,
            peak_bytes=self._peak,
            snapshot_bytes=self.snapshot_peak,
            output_bytes=self.output,
            accumulator_bytes=self.accumulator_bytes,
            rows_retained=self.rows_retained,
            streaming=self.mode == "simultaneous",
            atomic_scan=self.mode == "forked",
        )
