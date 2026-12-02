"""Expression language tests: NULLs, aggregates, and typed compile errors."""

from __future__ import annotations

import unittest

from batch_exec import ExprError, compile_expression


def col(name):
    return {"col": name}


class NullSemanticsTest(unittest.TestCase):
    def test_comparison_with_null_is_null_and_filter_rejects(self):
        expr = compile_expression({"op": "gt", "left": col("x"), "right": 0})
        self.assertFalse(expr.passes({"x": None}))
        self.assertEqual(expr.evaluate_value({"x": None}), None)

    def test_filter_must_be_boolean(self):
        expr = compile_expression(col("x"))
        with self.assertRaises(ExprError) as caught:
            expr.passes({"x": 5})
        self.assertEqual(caught.exception.kind, "non_boolean_filter")

    def test_null_filter_does_not_raise(self):
        expr = compile_expression(col("x"))
        self.assertFalse(expr.passes({"x": None}))

    def test_arithmetic_propagates_null(self):
        expr = compile_expression(
            {"op": "add", "left": col("x"), "right": {"op": "mul", "left": col("y"), "right": 2}}
        )
        self.assertEqual(expr.evaluate_value({"x": None, "y": 3}), None)
        self.assertEqual(expr.evaluate_value({"x": 1, "y": None}), None)
        self.assertEqual(expr.evaluate_value({"x": 1, "y": 3}), 7)

    def test_boolean_three_valued_logic(self):
        and_expr = compile_expression(
            {"op": "and", "left": col("a"), "right": col("b")}
        )
        self.assertFalse(and_expr.evaluate_value({"a": False, "b": None}))
        self.assertEqual(and_expr.evaluate_value({"a": True, "b": None}), None)
        or_expr = compile_expression({"op": "or", "left": col("a"), "right": col("b")})
        self.assertTrue(or_expr.evaluate_value({"a": True, "b": None}))
        self.assertEqual(or_expr.evaluate_value({"a": False, "b": None}), None)

    def test_comparison_does_not_treat_null_as_equal(self):
        expr = compile_expression({"op": "eq", "left": col("x"), "right": None})
        # SQL-style: NULL = NULL is NULL, so the filter does not pass it.
        self.assertFalse(expr.passes({"x": None}))
        # And 1 = NULL is also NULL (unknown), never TRUE.
        self.assertIsNone(expr.evaluate_value({"x": 1}))
        self.assertFalse(expr.passes({"x": 1}))

    def test_explicit_null_test_pattern(self):
        # Comparisons propagate NULL, so testing for NULL uses the predicate.
        expr = compile_expression({"op": "is_null", "arg": col("x")})
        self.assertTrue(expr.passes({"x": None}))
        self.assertFalse(expr.passes({"x": 1}))
        not_null = compile_expression({"op": "is_not_null", "arg": col("x")})
        self.assertFalse(not_null.passes({"x": None}))
        self.assertTrue(not_null.passes({"x": 1}))

    def test_conditional_branches(self):
        expr = compile_expression(
            {
                "if": {"op": "gt", "left": col("x"), "right": 0},
                "then": {"op": "mul", "left": col("x"), "right": 2},
                "else": 0,
            }
        )
        self.assertEqual(expr.evaluate_value({"x": 3}), 6)
        self.assertEqual(expr.evaluate_value({"x": -1}), 0)
        self.assertEqual(expr.evaluate_value({"x": None}), None)


class TypeErrorTest(unittest.TestCase):
    def test_division_by_zero_is_typed(self):
        expr = compile_expression(
            {"op": "div", "left": 1, "right": col("d")}
        )
        with self.assertRaises(ExprError) as caught:
            expr.evaluate_value({"d": 0})
        self.assertEqual(caught.exception.kind, "division_by_zero")

    def test_adding_string_and_number(self):
        expr = compile_expression({"op": "add", "left": col("x"), "right": 1})
        with self.assertRaises(ExprError) as caught:
            expr.evaluate_value({"x": "s"})
        self.assertEqual(caught.exception.kind, "type_error")

    def test_compare_bool_and_number(self):
        expr = compile_expression({"op": "lt", "left": col("x"), "right": 1})
        with self.assertRaises(ExprError) as caught:
            expr.evaluate_value({"x": True})
        self.assertEqual(caught.exception.kind, "type_error")

    def test_and_needs_booleans(self):
        expr = compile_expression({"op": "and", "left": col("x"), "right": True})
        with self.assertRaises(ExprError) as caught:
            expr.evaluate_value({"x": 1})
        self.assertEqual(caught.exception.kind, "type_error")

    def test_runtime_error_has_stage_and_message(self):
        expr = compile_expression({"op": "div", "left": 1, "right": col("d")})
        with self.assertRaises(ExprError) as caught:
            expr.evaluate_value({"d": 0})
        self.assertEqual(caught.exception.stage, "filter")
        self.assertIn("zero", caught.exception.message)


class CompileErrorTest(unittest.TestCase):
    def test_unknown_operator(self):
        with self.assertRaises(ExprError) as caught:
            compile_expression({"op": "xor", "left": 1, "right": 2})
        self.assertEqual(caught.exception.kind, "unknown_operator")

    def test_unknown_aggregate(self):
        with self.assertRaises(ExprError) as caught:
            compile_expression({"agg": "median", "arg": col("x")})
        self.assertEqual(caught.exception.kind, "unknown_aggregate")

    def test_missing_operand(self):
        with self.assertRaises(ExprError) as caught:
            compile_expression({"op": "add", "left": 1})
        self.assertEqual(caught.exception.kind, "missing_operand")

    def test_nested_aggregate_rejected(self):
        with self.assertRaises(ExprError) as caught:
            compile_expression({"agg": "sum", "arg": {"agg": "sum", "arg": col("x")}})
        self.assertEqual(caught.exception.kind, "nested_aggregate")

    def test_column_outside_aggregate_in_aggregate_expr(self):
        with self.assertRaises(ExprError) as caught:
            compile_expression({
                "op": "add",
                "left": {"agg": "sum", "arg": col("x")},
                "right": col("y"),
            })
        self.assertEqual(caught.exception.kind, "column_outside_aggregate")

    def test_aggregate_combination_is_allowed(self):
        expr = compile_expression({
            "op": "div",
            "left": {"agg": "sum", "arg": col("x")},
            "right": {"agg": "count_non_null", "arg": col("x")},
        })
        self.assertTrue(expr.is_aggregate)

    def test_unrecognized_node(self):
        with self.assertRaises(ExprError) as caught:
            compile_expression({"fun": "abs"})
        self.assertEqual(caught.exception.kind, "unknown_node")


class AggregateTest(unittest.TestCase):
    ROWS = [
        {"x": 1}, {"x": None}, {"x": 3}, {"x": "boom"},
    ]

    def _run(self, spec):
        expr = compile_expression(spec)
        state = {}
        for row in self.ROWS:
            expr.accumulate(state, row)
        return expr.finalize(state)

    def test_count_counts_rows_including_nulls(self):
        self.assertEqual(self._run({"agg": "count", "arg": {"col": "x"}}), 4)

    def test_count_non_null_ignores_nulls(self):
        rows = [{"x": 1}, {"x": None}, {"x": 3}]
        expr = compile_expression({"agg": "count_non_null", "arg": {"col": "x"}})
        state = {}
        for row in rows:
            expr.accumulate(state, row)
        self.assertEqual(expr.finalize(state), 2)

    def test_count_distinct_ignores_nulls(self):
        rows = [{"x": 1}, {"x": 1}, {"x": None}, {"x": 2}]
        expr = compile_expression({"agg": "count_distinct", "arg": {"col": "x"}})
        state = {}
        for row in rows:
            expr.accumulate(state, row)
        self.assertEqual(expr.finalize(state), 2)

    def test_sum_ignores_nulls(self):
        rows = [{"x": 1}, {"x": None}, {"x": 3}]
        expr = compile_expression({"agg": "sum", "arg": {"col": "x"}})
        state = {}
        for row in rows:
            expr.accumulate(state, row)
        self.assertEqual(expr.finalize(state), 4)

    def test_sum_of_all_nulls_is_zero(self):
        rows = [{"x": None}]
        expr = compile_expression({"agg": "sum", "arg": {"col": "x"}})
        state = {}
        for row in rows:
            expr.accumulate(state, row)
        self.assertEqual(expr.finalize(state), 0)

    def test_avg_all_nulls_is_null(self):
        expr = compile_expression({"agg": "avg", "arg": {"col": "x"}})
        state = {}
        expr.accumulate(state, {"x": None})
        self.assertIsNone(expr.finalize(state))

    def test_sum_of_string_raises(self):
        with self.assertRaises(ExprError) as caught:
            self._run({"agg": "sum", "arg": {"col": "x"}})
        self.assertEqual(caught.exception.kind, "type_error")
        self.assertEqual(caught.exception.stage, "aggregate")

    def test_min_max_over_null_free_values(self):
        rows = [{"x": 3}, {"x": 1}, {"x": 2}]
        minimum = compile_expression({"agg": "min", "arg": {"col": "x"}})
        maximum = compile_expression({"agg": "max", "arg": {"col": "x"}})
        state_min, state_max = {}, {}
        for row in rows:
            minimum.accumulate(state_min, row)
            maximum.accumulate(state_max, row)
        self.assertEqual(minimum.finalize(state_min), 1)
        self.assertEqual(maximum.finalize(state_max), 3)

    def test_min_mixed_types_raises(self):
        expr = compile_expression({"agg": "min", "arg": {"col": "x"}})
        state = {}
        expr.accumulate(state, {"x": 1})
        with self.assertRaises(ExprError) as caught:
            expr.accumulate(state, {"x": "s"})
        self.assertEqual(caught.exception.kind, "type_error")


if __name__ == "__main__":
    unittest.main()
