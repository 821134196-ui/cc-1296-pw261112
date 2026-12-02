"""Batch query executor.

A batch is a set of named queries over **one shared input scan**.  The scan is
shared; filters and aggregations are per-query.  Two execution modes:

``simultaneous`` (lockstep)
    The scan streams.  Each valid row is offered to every still-live query in
    the same step, then dropped.  Working set is O(1) rows plus per-query
    accumulators and retained output.

``forked`` (split)
    The scan first materializes a snapshot of the whole (validated) input.
    Each query then walks that snapshot independently.  Working set is O(N)
    rows plus per-query accumulators and retained output.

**Error isolation contract**

* A query's own expression failure (:class:`ExprError`) terminates that query
  only.  Other queries keep running and the shared scan keeps going.
* A bad input row is not an exception.  It is validated once by the shared
  scan and then *reported to every live query* according to that query's
  ``on_bad_row`` policy (``"skip"`` or ``"fail"``).  A query that skips it
  records a :class:`RowError` with ``action="skipped"``; a query that fails
  records ``action="aborted_query"`` and stops.  No query ever silently loses
  a row: every skipped bad row is in ``row_errors`` and every not-reached row
  is counted in ``coverage["rows_not_reached"]``.
* The producer itself raising is a :class:`SourceFailure`, which is
  batch-level: no query can finish.  In lockstep mode queries have already
  consumed partial input when it hits; in forked mode the scan happens before
  any query, so no query has consumed anything.  Both are reported as
  ``kind="scan"``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .errors import (
    ExprError,
    QueryErrorInfo,
    RowError,
    SourceFailure,
    truncate_raw,
)
from .expressions import Expression, compile_expression
from .memory import (
    MemoryLedger,
    MemoryReport,
    SNAPSHOT_ROW_OVERHEAD,
    estimate_row_bytes,
    estimate_value_bytes,
)
from .schema import Schema

BAD_ROW_POLICIES = ("skip", "fail")
MODES = ("simultaneous", "forked")


@dataclass(frozen=True)
class QuerySpec:
    """One query in the batch.

    ``filter`` must be a non-aggregate boolean expression; ``aggregate`` must
    be an aggregate expression.  Both may be present: the aggregate then folds
    only the rows that pass the filter.  With no aggregate, the query's result
    is the list of rows that pass (or all valid rows if there is no filter).
    """

    name: str
    filter: object | None = None
    aggregate: object | None = None
    on_bad_row: str | None = None  # None -> batch default


@dataclass
class QueryResult:
    name: str
    status: str  # "ok" | "failed"
    rows: list = field(default_factory=list)
    value: object = None
    is_aggregate: bool = False
    row_errors: list[RowError] = field(default_factory=list)
    error: QueryErrorInfo | None = None
    partial: bool = False
    stats: dict = field(default_factory=dict)
    coverage: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "name": self.name,
            "status": self.status,
            "is_aggregate": self.is_aggregate,
            "rows": self.rows,
            "value": self.value,
            "partial": self.partial,
            "row_errors": [e.as_dict() for e in self.row_errors],
            "error": self.error.as_dict() if self.error else None,
            "stats": self.stats,
            "coverage": self.coverage,
        }


@dataclass
class BatchResult:
    mode: str
    results: list[QueryResult]
    rows_produced: int
    rows_valid: int
    bad_rows: list[tuple[int, str, str]]  # (index, reason, raw repr)
    source_error: SourceFailure | None
    source_complete: bool
    memory: MemoryReport

    def by_name(self) -> dict[str, QueryResult]:
        return {r.name: r for r in self.results}

    def as_dict(self) -> dict:
        return {
            "mode": self.mode,
            "rows_produced": self.rows_produced,
            "rows_valid": self.rows_valid,
            "source_complete": self.source_complete,
            "bad_rows": [
                {"row_index": i, "reason": r, "raw": raw} for i, r, raw in self.bad_rows
            ],
            "source_error": (
                {"message": self.source_error.message, "row_index": self.source_error.row_index}
                if self.source_error
                else None
            ),
            "queries": [r.as_dict() for r in self.results],
            "memory": self.memory.as_dict(),
        }


class _QueryRun:
    """Mutable per-query execution state, fully isolated per query."""

    __slots__ = (
        "spec",
        "policy",
        "mode",
        "filter_expr",
        "agg_expr",
        "status",
        "rows",
        "agg_state",
        "value",
        "error",
        "row_errors",
        "rows_accounted",
        "rows_fed",
        "rows_filtered_out",
        "rows_matched",
        "bad_rows_reported",
        "partial",
        "ledger",
        "compile_error",
    )

    def __init__(self, spec: QuerySpec, policy: str, mode: str = "simultaneous") -> None:
        self.spec = spec
        self.policy = policy
        self.mode = mode
        self.filter_expr: Expression | None = None
        self.agg_expr: Expression | None = None
        self.status = "active"
        self.rows: list[dict] = []
        self.agg_state: dict = {}
        self.value = None
        self.error: QueryErrorInfo | None = None
        self.row_errors: list[RowError] = []
        self.rows_accounted = 0
        self.rows_fed = 0
        self.rows_filtered_out = 0
        self.rows_matched = 0
        self.bad_rows_reported = 0
        self.partial = False
        self.ledger: MemoryLedger | None = None
        self.compile_error: ExprError | None = None

    # -- setup -------------------------------------------------------------

    def compile(self) -> None:
        try:
            if self.spec.filter is not None:
                expr = compile_expression(self.spec.filter)
                if expr.is_aggregate:
                    raise ExprError(
                        "aggregate_in_filter",
                        f"query {self.spec.name!r}: filter must not be an aggregate expression",
                        stage="compile",
                    )
                self.filter_expr = expr
            if self.spec.aggregate is not None:
                expr = compile_expression(self.spec.aggregate)
                if not expr.is_aggregate:
                    raise ExprError(
                        "not_an_aggregate",
                        f"query {self.spec.name!r}: aggregate expression has no aggregate",
                        stage="compile",
                    )
                self.agg_expr = expr
        except ExprError as exc:
            self.compile_error = exc
            self.fail("expression", exc.message, exc.kind, stage="compile", row_index=None)

    @property
    def is_aggregate(self) -> bool:
        return self.agg_expr is not None

    @property
    def live(self) -> bool:
        return self.status == "active"

    # -- events ------------------------------------------------------------

    def fail(self, kind: str, message: str, subkind: str | None = None, *, row_index=None, stage=None) -> None:
        self.status = "failed"
        self.error = QueryErrorInfo(
            kind=kind,
            message=message if subkind is None else f"[{subkind}] {message}",
            row_index=row_index,
            stage=stage,
        )

    def on_bad_row(self, index: int, reason: str, raw: str) -> None:
        """Apply this query's policy to one bad input row."""
        if not self.live:
            return
        # The row is accounted for whether skipped or fatal: it is never
        # silently absent from this query's view of the input.
        self.rows_accounted += 1
        if self.policy == "fail":
            self.row_errors.append(
                RowError(index, reason, "aborted_query", raw)
            )
            self.bad_rows_reported += 1
            self.fail(
                "bad_row",
                f"bad input row {index}: {reason}",
                row_index=index,
                stage="row_validation",
            )
        else:
            self.row_errors.append(RowError(index, reason, "skipped", raw))
            self.bad_rows_reported += 1

    def on_source_failure(self, exc: SourceFailure, *, consumed: bool) -> None:
        self.partial = consumed and (self.rows_fed > 0 or self.rows_accounted > 0)
        self.fail("scan", f"shared scan failed: {exc.message}", row_index=exc.row_index, stage="scan")

    def on_row(self, index: int, row: dict) -> None:
        """Offer one valid row to this query."""
        if not self.live:
            return
        self.rows_accounted += 1
        self.rows_fed += 1
        if self.filter_expr is not None:
            try:
                passed = self.filter_expr.passes(row)
            except ExprError as exc:
                self.fail("expression", exc.message, exc.kind, row_index=index, stage="filter")
                return
            if not passed:
                self.rows_filtered_out += 1
                return
        self.rows_matched += 1
        if self.agg_expr is not None:
            try:
                self.agg_expr.accumulate(self.agg_state, row)
            except ExprError as exc:
                self.fail("expression", exc.message, exc.kind, row_index=index, stage="aggregate")
                return
        else:
            self.rows.append(row)
            if self.ledger is not None:
                # In forked mode the row already lives in the snapshot, so the
                # result list costs only a reference.  In lockstep mode this
                # list is what keeps the row alive at all.
                if self.mode == "forked":
                    self.ledger.retain_output(8)
                else:
                    self.ledger.retain_output(SNAPSHOT_ROW_OVERHEAD + estimate_value_bytes(row))

    def finish(self) -> None:
        if not self.live:
            return
        if self.agg_expr is not None:
            try:
                self.value = self.agg_expr.finalize(self.agg_state)
            except ExprError as exc:
                self.fail("expression", exc.message, exc.kind, stage="aggregate")
                return
            if self.ledger is not None:
                self.ledger.retain_output(estimate_value_bytes(self.value))
        self.status = "ok"

    # -- result ------------------------------------------------------------

    def result(self, source_rows: int | None, *, reached_end: bool) -> QueryResult:
        accounted = self.rows_accounted
        not_reached = None if source_rows is None else max(source_rows - accounted, 0)
        stats = {
            "rows_fed": self.rows_fed,
            "rows_filtered_out": self.rows_filtered_out,
            "rows_matched": self.rows_matched,
            "bad_rows_reported": self.bad_rows_reported,
            "output_rows": len(self.rows),
        }
        coverage = {
            "source_rows": source_rows,
            "source_complete": reached_end,
            "rows_accounted": accounted,
            "rows_not_reached": not_reached,
            "bad_rows_reported": self.bad_rows_reported,
        }
        return QueryResult(
            name=self.spec.name,
            status=self.status,
            rows=self.rows,
            value=self.value,
            is_aggregate=self.is_aggregate,
            row_errors=self.row_errors,
            error=self.error,
            partial=self.partial,
            stats=stats,
            coverage=coverage,
        )


def execute_batch(
    source,
    queries: list[QuerySpec],
    *,
    schema: Schema | None = None,
    on_bad_row: str = "skip",
    mode: str = "simultaneous",
) -> BatchResult:
    """Run ``queries`` over ``source`` in the requested mode.

    ``source`` is any iterable of raw rows.  ``schema`` is inferred from a
    materialized copy when omitted -- pass it explicitly for generator sources
    (or use ``schema=None`` to accept any mapping).  Validation therefore
    requires a schema; without one, rows are accepted as-is.
    """
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}; choose from {MODES}")
    if on_bad_row not in BAD_ROW_POLICIES:
        raise ValueError(f"unknown on_bad_row policy {on_bad_row!r}; choose from {BAD_ROW_POLICIES}")

    if mode == "forked":
        return _execute_forked(source, queries, schema, on_bad_row)

    # Simultaneous mode needs a schema up front; a generator cannot be peeked
    # at, so materializing just for inference is itself an O(N) cost.  Callers
    # with generator sources should pass a schema (tests do).
    if schema is None and not isinstance(source, (list, tuple)):
        raise ValueError(
            "simultaneous mode needs an explicit schema for non-sequence sources; "
            "pass schema=Schema(...) or use mode='forked'"
        )
    return _execute_simultaneous(source, queries, schema, on_bad_row)


# --------------------------------------------------------------------------
# Simultaneous (lockstep streaming)
# --------------------------------------------------------------------------


def _execute_simultaneous(source, queries, schema, on_bad_row) -> BatchResult:
    if schema is None:
        schema = Schema.infer(list(source))
        source = list(source)
    runs = [_make_run(spec, on_bad_row, mode="simultaneous") for spec in queries]
    ledger = MemoryLedger("simultaneous", len(runs))
    for run in runs:
        run.ledger = ledger

    bad_rows: list[tuple[int, str, str]] = []
    valid = 0
    produced = 0
    source_error: SourceFailure | None = None
    reached_end = True
    iterator = iter(source)

    while True:
        try:
            raw = next(iterator)
        except StopIteration:
            break
        except SourceFailure as exc:
            source_error = exc
            for run in runs:
                run.on_source_failure(exc, consumed=True)
            reached_end = False
            break
        except Exception as exc:  # producer bug is still a scan failure
            source_error = SourceFailure(str(exc), row_index=produced)
            for run in runs:
                run.on_source_failure(source_error, consumed=True)
            reached_end = False
            break
        index = produced
        produced += 1
        raw_repr = truncate_raw(raw)
        nbytes = estimate_row_bytes(raw, raw_repr=raw_repr)
        ledger.transient_row(nbytes)

        issue = schema.validate(raw) if schema is not None else None
        if issue is not None:
            bad_rows.append((index, issue.reason, raw_repr))
            for run in runs:
                run.on_bad_row(index, issue.reason, raw_repr)
            continue

        valid += 1
        for run in runs:
            run.on_row(index, raw)

    for run in runs:
        run.finish()

    results = [run.result(produced, reached_end=reached_end) for run in runs]
    ledger.release_snapshot()
    return BatchResult(
        mode="simultaneous",
        results=results,
        rows_produced=produced,
        rows_valid=valid,
        bad_rows=bad_rows,
        source_error=source_error,
        source_complete=reached_end,
        memory=ledger.report(),
    )


# --------------------------------------------------------------------------
# Forked (materialized snapshot, independent per-query walks)
# --------------------------------------------------------------------------


def _execute_forked(source, queries, schema, on_bad_row) -> BatchResult:
    entries: list[tuple] = []
    bad_rows: list[tuple[int, str, str]] = []
    valid = 0
    produced = 0
    ledger = MemoryLedger("forked", len(queries))
    source_error: SourceFailure | None = None

    # One shared scan: validate every row exactly once, then keep it.
    iterator = iter(source)
    while True:
        try:
            raw = next(iterator)
        except StopIteration:
            break
        except SourceFailure as exc:
            source_error = exc
            break
        except Exception as exc:
            source_error = SourceFailure(str(exc), row_index=produced)
            break
        index = produced
        produced += 1
        raw_repr = truncate_raw(raw)
        issue = schema.validate(raw) if schema is not None else None
        if issue is not None:
            bad_rows.append((index, issue.reason, raw_repr))
            entries.append(("bad", index, issue.reason, raw_repr))
            continue
        valid += 1
        nbytes = SNAPSHOT_ROW_OVERHEAD + estimate_row_bytes(raw, raw_repr=raw_repr)
        ledger.materialize_row(nbytes)
        entries.append(("row", index, raw, nbytes))

    if schema is None and not isinstance(source, (list, tuple)):
        raise ValueError("forked mode also needs a schema for non-sequence sources")

    runs = [_make_run(spec, on_bad_row, mode="forked") for spec in queries]
    for run in runs:
        run.ledger = ledger

    if source_error is not None:
        # The scan never completed, so no query ran at all: a clean cut.
        for run in runs:
            run.on_source_failure(source_error, consumed=False)
        results = [run.result(None, reached_end=False) for run in runs]
        ledger.release_snapshot()
        return BatchResult(
            mode="forked",
            results=results,
            rows_produced=produced,
            rows_valid=valid,
            bad_rows=bad_rows,
            source_error=source_error,
            source_complete=False,
            memory=ledger.report(),
        )

    # Each query walks the snapshot independently; one query's failure or
    # abort never shortens another query's walk.
    for run in runs:
        for entry in entries:
            if not run.live:
                break
            if entry[0] == "bad":
                _, index, reason, raw_repr = entry
                run.on_bad_row(index, reason, raw_repr)
            else:
                _, index, row, _nbytes = entry
                run.on_row(index, row)
        run.finish()

    results = [run.result(produced, reached_end=True) for run in runs]
    ledger.release_snapshot()
    return BatchResult(
        mode="forked",
        results=results,
        rows_produced=produced,
        rows_valid=valid,
        bad_rows=bad_rows,
        source_error=None,
        source_complete=True,
        memory=ledger.report(),
    )


def _make_run(spec: QuerySpec, batch_policy: str, *, mode: str) -> _QueryRun:
    policy = spec.on_bad_row or batch_policy
    if policy not in BAD_ROW_POLICIES:
        raise ValueError(
            f"query {spec.name!r}: unknown on_bad_row policy {policy!r}; choose from {BAD_ROW_POLICIES}"
        )
    run = _QueryRun(spec, policy)
    run.compile()
    return run


def compare_modes(
    source,
    queries: list[QuerySpec],
    *,
    schema: Schema | None = None,
    on_bad_row: str = "skip",
) -> dict:
    """Run the batch both ways and return a structured comparison.

    Equivalence is checked on results (query status, values, output rows, row
    errors).  Memory and failure-atomicity differences are reported, not
    asserted: they are the point of the comparison.
    """
    sim = execute_batch(
        source, queries, schema=schema, on_bad_row=on_bad_row, mode="simultaneous"
    )
    fork = execute_batch(
        source, queries, schema=schema, on_bad_row=on_bad_row, mode="forked"
    )
    sim_by = sim.by_name()
    fork_by = fork.by_name()
    per_query = []
    for name in sim_by:
        a = sim_by[name]
        b = fork_by[name]
        same = (
            a.status == b.status
            and a.value == b.value
            and a.rows == b.rows
            and [e.as_dict() for e in a.row_errors] == [e.as_dict() for e in b.row_errors]
        )
        per_query.append(
            {
                "query": name,
                "equivalent": same,
                "status": {"simultaneous": a.status, "forked": b.status},
                "value": {"simultaneous": a.value, "forked": b.value},
                "output_rows": {
                    "simultaneous": len(a.rows),
                    "forked": len(b.rows),
                },
                "row_errors": {
                    "simultaneous": len(a.row_errors),
                    "forked": len(b.row_errors),
                },
            }
        )
    return {
        "equivalent": all(q["equivalent"] for q in per_query),
        "per_query": per_query,
        "memory": {
            "simultaneous": sim.memory.as_dict(),
            "forked": fork.memory.as_dict(),
            "snapshot_extra_bytes": (
                fork.memory.peak_bytes - sim.memory.peak_bytes
            ),
        },
        "rows": {
            "produced": {"simultaneous": sim.rows_produced, "forked": fork.rows_produced},
            "valid": sim.rows_valid,
            "bad": len(sim.bad_rows),
        },
        "source_complete": {
            "simultaneous": sim.source_complete,
            "forked": fork.source_complete,
        },
    }
