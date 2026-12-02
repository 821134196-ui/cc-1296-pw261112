"""Fixture table with NULLs and bad rows, shared by the test modules.

The valid rows contain NULLs in ``amount``/``flag`` so NULL semantics is
exercised; the bad rows cover missing column, wrong type, and non-mapping.
Positions are interleaved so a query can meet a bad row before, between, and
after good ones.
"""

from __future__ import annotations

ROWS_VALID = [
    {"id": 1, "cat": "a", "amount": 10, "flag": True},
    {"id": 2, "cat": "b", "amount": None, "flag": False},
    {"id": 3, "cat": "a", "amount": -5, "flag": None},
    {"id": 4, "cat": "b", "amount": 0, "flag": True},
    {"id": 5, "cat": "a", "amount": 2.5, "flag": False},
]

BAD_ROWS = [
    ({"id": 6, "cat": "c", "flag": True}, "missing column(s): amount"),
    ({"id": 7, "cat": "a", "amount": "x", "flag": True}, "column 'amount' expected float, got str"),
    ("not a mapping", "row is not a mapping (got str)"),
]

# Interleave: valid 0,1 | bad | valid 2,3 | bad | valid 4 | bad
TABLE = [
    ROWS_VALID[0],  # 0
    ROWS_VALID[1],  # 1
    BAD_ROWS[0][0],  # 2
    ROWS_VALID[2],  # 3
    ROWS_VALID[3],  # 4
    BAD_ROWS[1][0],  # 5
    ROWS_VALID[4],  # 6
    BAD_ROWS[2][0],  # 7
]

BAD_INDICES = [2, 5, 7]


def schema():
    from batch_exec import Schema

    return Schema(
        ("id", "cat", "amount", "flag"),
        {"id": "int", "cat": "str", "amount": "float", "flag": "bool"},
    )


def queries(on_bad_row: str = "skip"):
    from batch_exec import QuerySpec

    return [
        QuerySpec("cat_a_sum", filter={
            "op": "eq", "left": {"col": "cat"}, "right": "a",
        }, aggregate={"agg": "sum", "arg": {"col": "amount"}}),
        QuerySpec("cat_b_rows", filter={
            "op": "eq", "left": {"col": "cat"}, "right": "b",
        }),
        QuerySpec("count_all", aggregate={"agg": "count", "arg": {"col": "id"}}),
        QuerySpec("amount_nonneg", filter={
            "op": "ge", "left": {"col": "amount"}, "right": 0,
        }),
        QuerySpec("amount_is_null", filter={
            "op": "is_null", "arg": {"col": "amount"},
        }),
        QuerySpec("distinct_cat", aggregate={"agg": "count_distinct", "arg": {"col": "cat"}}),
    ]


# Expected results over the 5 valid rows, policy="skip".
EXPECTED = {
    "cat_a_sum": 7.5,                       # 10 + -5 + 2.5
    "cat_b_rows": [
        {"id": 2, "cat": "b", "amount": None, "flag": False},
        {"id": 4, "cat": "b", "amount": 0, "flag": True},
    ],
    "count_all": 5,
    "amount_nonneg": [
        {"id": 1, "cat": "a", "amount": 10, "flag": True},
        {"id": 4, "cat": "b", "amount": 0, "flag": True},
        {"id": 5, "cat": "a", "amount": 2.5, "flag": False},
    ],
    "amount_is_null": [
        {"id": 2, "cat": "b", "amount": None, "flag": False},
    ],
    "distinct_cat": 2,                      # "a" and "b"
}

ALL_NAMES = list(EXPECTED)
