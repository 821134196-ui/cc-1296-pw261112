"""Runnable demonstration for the batch query executor.

Runs the small NULL/bad-row table through both modes, prints each query's
result and row errors, then prints the mode comparison (equivalence + memory).

    python3 -m demo
"""

from __future__ import annotations

import json

from batch_exec import QuerySpec, Schema, compare_modes, execute_batch

import tests.fixtures as fx


def main() -> None:
    schema = fx.schema()
    rows = fx.TABLE

    print("=" * 72)
    print(f"INPUT: {len(rows)} rows, bad row indices {fx.BAD_INDICES}")
    print("=" * 72)

    for mode in ("simultaneous", "forked"):
        result = execute_batch(rows, fx.queries(), schema=schema, mode=mode)
        print(f"\n--- mode={mode}  peak={result.memory.peak_bytes}B "
              f"(snapshot={result.memory.snapshot_bytes}B) ---")
        for q in result.results:
            shown = q.rows if len(q.rows) <= 3 else [f"{len(q.rows)} rows"]
            print(f"  {q.name:<14} status={q.status:<7} "
                  f"value={q.value!r:<8} rows={shown}")
            print(f"  {'':<14} bad_rows={[e.row_index for e in q.row_errors]} "
                  f"not_reached={q.coverage['rows_not_reached']}")

    print("\n" + "=" * 72)
    print("MODE COMPARISON")
    print("=" * 72)
    comparison = compare_modes(rows, fx.queries(), schema=schema)
    print(json.dumps(comparison, indent=2, default=str))

    # A single broken query must not disturb the rest of the batch.
    print("\n" + "=" * 72)
    print("ERROR ISOLATION: one query divides by (amount - amount)")
    print("=" * 72)
    broken = list(fx.queries())
    broken.insert(
        1,
        QuerySpec(
            "broken_div",
            filter={
                "op": "eq",
                "left": {"op": "div", "left": {"col": "amount"},
                         "right": {"op": "sub", "left": {"col": "amount"},
                                   "right": {"col": "amount"}}},
                "right": 1,
            },
        ),
    )
    result = execute_batch(rows, broken, schema=schema, mode="simultaneous")
    for q in result.results:
        detail = q.error.as_dict() if q.error else "none"
        print(f"  {q.name:<14} status={q.status:<7} error={detail}")


if __name__ == "__main__":
    main()
