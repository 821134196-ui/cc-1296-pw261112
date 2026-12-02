# Batch Query Executor

A batch is a set of named queries run over **one shared input scan**. Filters
and aggregations are per-query. Two execution modes share one semantic model:

| mode | scan | working set | failure atomicity |
|---|---|---|---|
| `simultaneous` | streams; each row is offered to every live query, then dropped | O(1) rows + accumulators | not atomic — a mid-scan source failure leaves queries partially fed |
| `forked` | materializes a validated snapshot first, then each query walks it | O(N) rows + accumulators | atomic — a scan failure means no query ran |

## Error isolation contract

Three distinct channels, deliberately not conflated:

1. **Expression error** (`ExprError`) — a query's own filter/aggregate is
   wrong (unknown operator, division by zero, bad operand type, non-boolean
   filter). It terminates **that query only**; the scan and other queries
   continue. Reported as `status="failed"`, `error.kind="expression"`, with
   the offending `row_index` and `stage` (`filter` / `aggregate` / `compile`).
2. **Bad input row** — a produced row fails schema validation (missing
   column, unexpected column, wrong type, non-mapping). This is data, not an
   exception. The scan validates it once and reports it to **every live
   query** per that query's `on_bad_row` policy:
   - `"skip"` → query continues; a `RowError(action="skipped")` is recorded.
   - `"fail"` → query stops; a `RowError(action="aborted_query")` is recorded
     and `error.kind="bad_row"` names the row.

   A query never silently loses a row: skipped bad rows are in `row_errors`,
   and rows it never reached are counted in `coverage["rows_not_reached"]`.
3. **Source failure** (`SourceFailure`) — the producer (iterator) itself
   raises. Batch-level: every query fails with `error.kind="scan"`. In
   `simultaneous` mode each query's `partial` flag is true if it had consumed
   anything; in `forked` mode `rows_fed == 0` and `partial == false` because
   the scan precedes all queries.

## Expressions

Plain dicts, compiled once (`compile_expression`) with structural errors
raised at compile time. Scalars: literals, `{"col": name}`, binary ops
(`add sub mul div mod eq ne lt le gt ge and or`), unary ops
(`neg not is_null is_not_null`), `{"if","then","else"}`, and aggregates
(`sum count count_non_null count_distinct min max avg`) which may be combined
(`sum(x) / count_non_null(x)`) but not nested.

NULL semantics follow SQL intuition: arithmetic/comparisons with NULL yield
NULL; `and`/`or` are three-valued; aggregates ignore NULLs (`sum` of nothing
is 0, `min`/`max`/`avg` of nothing is NULL). Testing for NULL uses
`is_null`/`is_not_null` (a comparison with NULL is NULL, not TRUE).
A filter must evaluate to a boolean or NULL; any other type is
`non_boolean_filter` rather than a silent drop.

## Files

- `batch_exec/expressions.py` — parser/compiler/evaluator
- `batch_exec/schema.py` — schema + bad-row validation
- `batch_exec/engine.py` — both execution modes, `compare_modes`
- `batch_exec/errors.py` — typed error/row-error records
- `batch_exec/memory.py` — deterministic working-set accounting
- `tests/fixtures.py` — the small table with NULLs and bad rows
- `tests/test_expressions.py`, `tests/test_engine.py`
- `demo.py` — prints golden results, the mode comparison, and isolation

## Run

```bash
python3 -m unittest discover -s tests -t .
python3 -m demo
```

## Memory comparison

`compare_modes` runs the batch both ways and reports (not asserts) the
difference: `peak_bytes`, `snapshot_bytes`, `output_bytes`,
`accumulator_bytes`, `rows_retained`, plus `streaming` and `atomic_scan`
flags. Estimates use `sys.getsizeof` with fixed container overheads; they are
deterministic and mode-independent for the same value, which is what the
comparison needs. Tested behavior: the forked peak grows with N (the retained
snapshot), the lockstep peak is flat in N, and query results and row errors
are identical across modes.
