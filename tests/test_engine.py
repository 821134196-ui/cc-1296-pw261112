"""Batch executor tests over the small NULL/bad-row table.

Covers the error-isolation contract, bad-row reporting under each policy,
source failure behavior, mode equivalence, and the memory comparison.
"""

from __future__ import annotations

import unittest

from batch_exec import (
    BatchResult,
    ExprError,
    QueryResult,
    QuerySpec,
    Schema,
    SourceFailure,
    compare_modes,
    execute_batch,
)

import tests.fixtures as fx


class _BrokenSource:
    """Yields good rows, then raises a SourceFailure at ``fail_at``."""

    def __init__(self, rows, fail_at):
        self.rows = rows
        self.fail_at = fail_at

    def __iter__(self):
        for i, row in enumerate(self.rows):
            if i == self.fail_at:
                raise SourceFailure("disk exploded", row_index=i)
            yield row


def _run(mode="simultaneous", policy="skip", queries=None, rows=None, schema=None):
    return execute_batch(
        fx.TABLE if rows is None else rows,
        fx.queries() if queries is None else queries,
        schema=fx.schema() if schema is None else schema,
        on_bad_row=policy,
        mode=mode,
    )


class GoldenResultsTest(unittest.TestCase):
    """Every query's result and per-row error against hand-checked values."""

    def _assert_expected(self, result: BatchResult):
        by = result.by_name()
        self.assertEqual(len(by), len(fx.EXPECTED))
        for name, expected in fx.EXPECTED.items():
            q = by[name]
            self.assertEqual(q.status, "ok", name)
            self.assertIsNone(q.error, name)
            if isinstance(expected, list):
                self.assertEqual(q.rows, expected, name)
            else:
                self.assertEqual(q.value, expected, name)
            # Every query hears about every bad row; none silently vanish.
            self.assertEqual(
                [e.row_index for e in q.row_errors], fx.BAD_INDICES, name
            )
            self.assertEqual(
                [e.action for e in q.row_errors], ["skipped"] * 3, name
            )
            self.assertEqual(q.coverage["rows_accounted"], len(fx.TABLE), name)
            self.assertEqual(q.coverage["rows_not_reached"], 0, name)

    def test_simultaneous_golden(self):
        self._assert_expected(_run("simultaneous"))

    def test_forked_golden(self):
        self._assert_expected(_run("forked"))

    def test_bad_rows_are_reported_at_batch_level(self):
        result = _run()
        self.assertEqual([i for i, _, _ in result.bad_rows], fx.BAD_INDICES)
        self.assertEqual(result.rows_produced, len(fx.TABLE))
        self.assertEqual(result.rows_valid, len(fx.ROWS_VALID))
        self.assertTrue(result.source_complete)

    def test_source_error_is_reported_not_dropped(self):
        result = _run(rows=_BrokenSource(fx.TABLE, fail_at=3))
        self.assertIsNotNone(result.source_error)
        self.assertEqual(result.source_error.row_index, 3)
        self.assertEqual(result.rows_produced, 3)
        self.assertFalse(result.source_complete)
        for q in result.results:
            self.assertEqual(q.status, "failed")
            self.assertEqual(q.error.kind, "scan")
            self.assertIsNotNone(q.partial)


class ErrorIsolationTest(unittest.TestCase):
    def test_one_bad_expression_kills_only_its_query(self):
        rows = [{"x": i} for i in range(1, 6)]
        schema = Schema(("x",), {"x": "int"})
        queries = [
            QuerySpec("good_sum", aggregate={"agg": "sum", "arg": {"col": "x"}}),
            QuerySpec("div_by_row", filter={
                "op": "eq",
                "left": {"col": "x"},
                "right": {"op": "div", "left": {"col": "x"}, "right": {"op": "sub", "left": {"col": "x"}, "right": 3}},
            }),
            QuerySpec("good_rows", filter={
                "op": "gt", "left": {"col": "x"}, "right": 2,
            }),
        ]
        for mode in ("simultaneous", "forked"):
            result = execute_batch(rows, queries, schema=schema, mode=mode)
            by = result.by_name()
            self.assertEqual(by["good_sum"].status, "ok")
            self.assertEqual(by["good_sum"].value, 15)
            self.assertEqual(by["div_by_row"].status, "failed")
            self.assertEqual(by["div_by_row"].error.kind, "expression")
            self.assertEqual(by["div_by_row"].error.row_index, 2)  # x-3 == 0 at row index 2
            self.assertEqual(len(by["good_rows"].rows), 3)
            self.assertEqual(by["good_rows"].status, "ok")

    def test_compile_failure_is_isolated(self):
        rows = [{"x": 1}, {"x": 2}]
        queries = [
            QuerySpec("bad", filter={"op": "nope", "left": {"col": "x"}, "right": 1}),
            QuerySpec("good", aggregate={"agg": "sum", "arg": {"col": "x"}}),
        ]
        result = execute_batch(rows, queries, schema=Schema(("x",), {"x": "int"}))
        by = result.by_name()
        self.assertEqual(by["bad"].status, "failed")
        self.assertEqual(by["bad"].error.stage, "compile")
        self.assertEqual(by["good"].status, "ok")
        self.assertEqual(by["good"].value, 3)

    def test_missing_column_reads_null_not_an_error(self):
        # Unknown column -> NULL at runtime, so it never raises on its own.
        expr_rows = [{"x": None}]
        result = execute_batch(
            expr_rows,
            [QuerySpec("q", aggregate={"agg": "count", "arg": {"col": "ghost"}})],
            schema=Schema(("x",), {"x": "int"}),
        )
        q = result.results[0]
        self.assertEqual(q.status, "ok")
        self.assertEqual(q.value, 1)  # count counts the row


class BadRowPolicyTest(unittest.TestCase):
    def test_skip_reports_every_bad_row(self):
        for mode in ("simultaneous", "forked"):
            result = _run(mode, "skip")
            for q in result.results:
                self.assertEqual(q.status, "ok")
                self.assertEqual(len(q.row_errors), 3)
                self.assertEqual(q.coverage["bad_rows_reported"], 3)

    def test_fail_policy_terminates_query_and_marks_partial_view(self):
        queries = fx.queries()
        queries[0] = QuerySpec(
            "cat_a_sum",
            filter={"op": "eq", "left": {"col": "cat"}, "right": "a"},
            aggregate={"agg": "sum", "arg": {"col": "amount"}},
            on_bad_row="fail",
        )
        for mode in ("simultaneous", "forked"):
            result = _run(mode, "skip", queries=queries)
            q = result.by_name()["cat_a_sum"]
            self.assertEqual(q.status, "failed")
            self.assertEqual(q.error.kind, "bad_row")
            self.assertEqual(q.error.row_index, fx.BAD_INDICES[0])
            # The fatal row is reported as aborted, not hidden.
            self.assertEqual(q.row_errors[0].action, "aborted_query")
            self.assertEqual(q.row_errors[0].row_index, 2)
            # The query did account for rows before the break: 0,1,2.
            self.assertEqual(q.coverage["rows_accounted"], 3)
            self.assertEqual(q.coverage["rows_not_reached"], len(fx.TABLE) - 3)
            # Other queries are untouched.
            for other in ("cat_b_rows", "count_all", "amount_nonneg"):
                o = result.by_name()[other]
                self.assertEqual(o.status, "ok", other)
                self.assertEqual(o.coverage["rows_accounted"], len(fx.TABLE), other)

    def test_batch_default_fail_policy(self):
        for mode in ("simultaneous", "forked"):
            result = _run(mode, "fail")
            for q in result.results:
                self.assertEqual(q.status, "failed")
                self.assertEqual(q.coverage["rows_not_reached"], len(fx.TABLE) - 3)

    def test_unknown_policy_is_rejected(self):
        with self.assertRaises(ValueError):
            execute_batch(fx.TABLE, fx.queries(), schema=fx.schema(), on_bad_row="explode")


class ModeEquivalenceTest(unittest.TestCase):
    def test_compare_modes_reports_equivalence_and_memory(self):
        comparison = compare_modes(fx.TABLE, fx.queries(), schema=fx.schema())
        self.assertTrue(comparison["equivalent"])
        for entry in comparison["per_query"]:
            self.assertTrue(entry["equivalent"], entry["query"])
        mem = comparison["memory"]
        self.assertGreater(mem["forked"]["peak_bytes"], mem["simultaneous"]["peak_bytes"])
        self.assertGreater(mem["forked"]["snapshot_bytes"], 0)
        self.assertEqual(mem["simultaneous"]["snapshot_bytes"], 0)
        self.assertTrue(mem["simultaneous"]["streaming"])
        self.assertFalse(mem["forked"]["streaming"])
        self.assertTrue(mem["simultaneous"]["atomic_scan"] is False)
        self.assertTrue(mem["forked"]["atomic_scan"] is True)

    def test_same_inputs_same_values_for_all_modes(self):
        sim = _run("simultaneous").as_dict()
        fork = _run("forked").as_dict()
        for key in ("bad_rows", "rows_valid", "rows_produced"):
            self.assertEqual(sim[key], fork[key], key)
        for a, b in zip(sim["queries"], fork["queries"]):
            for key in ("name", "status", "value", "rows", "row_errors", "error", "coverage"):
                self.assertEqual(a[key], b[key], (a["name"], key))

    def test_invalid_mode_rejected(self):
        with self.assertRaises(ValueError):
            execute_batch(fx.TABLE, fx.queries(), schema=fx.schema(), mode="lazy")


class MemoryTest(unittest.TestCase):
    def test_forked_snapshot_grows_with_input(self):
        def peak(mode, n):
            rows = [{"x": i, "pad": "y" * 40} for i in range(n)]
            result = execute_batch(
                rows,
                [QuerySpec("s", aggregate={"agg": "sum", "arg": {"col": "x"}})],
                schema=Schema(("x", "pad"), {"x": "int", "pad": "str"}),
                mode=mode,
            )
            return result.memory.peak_bytes

        # Lockstep working set is flat in N; forked grows roughly linearly.
        small_sim, big_sim = peak("simultaneous", 20), peak("simultaneous", 200)
        small_fork, big_fork = peak("forked", 20), peak("forked", 200)
        self.assertLess(big_sim - small_sim, 100)
        self.assertGreater(big_fork - small_fork, 10_000)

    def test_retained_output_rows_counted(self):
        result = _run("forked")
        q = result.by_name()["cat_b_rows"]
        self.assertEqual(result.memory.rows_retained, 0)  # snapshot released
        self.assertEqual(len(q.rows), 2)


class SourceFailureTest(unittest.TestCase):
    def test_simultaneous_sees_partial_then_fails(self):
        result = _run("simultaneous", rows=_BrokenSource(fx.TABLE, fail_at=3))
        q = result.by_name()["count_all"]
        self.assertEqual(q.error.kind, "scan")
        self.assertEqual(q.stats["rows_fed"], 2)  # rows 0,1 before row 2 (bad) and break at 3
        self.assertTrue(q.partial)

    def test_forked_has_consumed_nothing_when_scan_fails(self):
        # In forked mode the scan precedes queries, so a scan failure means
        # zero rows fed and no partial aggregate.
        result = _run("forked", rows=_BrokenSource(fx.TABLE, fail_at=3))
        q = result.by_name()["count_all"]
        self.assertEqual(q.error.kind, "scan")
        self.assertEqual(q.stats["rows_fed"], 0)
        self.assertFalse(q.partial)
        self.assertIsNone(q.coverage["rows_not_reached"])


if __name__ == "__main__":
    unittest.main()
