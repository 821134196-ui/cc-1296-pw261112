"""Error types shared by the batch query executor.

Two error channels are deliberately kept apart:

* :class:`ExprError` -- a query's *own* expression is wrong (unknown column,
  division by zero, bad operand type, malformed operator tree...).  It kills
  the query that evaluates it and nothing else.
* :class:`SourceFailure` -- the shared scan itself blew up (the producer
  raised).  This is a batch-level event, not a per-row event.

Bad *rows* (a row that fails schema validation) are not exceptions: they are
data-level facts that every query must hear about according to its own
``on_bad_row`` policy.  They are represented by :class:`RowError` entries in
each query result, so a row is never silently dropped for a query.
"""

from __future__ import annotations

from dataclasses import dataclass


class ExprError(Exception):
    """A failure inside one query's filter/aggregate expression.

    ``kind`` is a stable machine-readable tag (``unknown_operator``,
    ``unknown_column``, ``bad_arity``, ``type_error``,
    ``division_by_zero``, ``non_boolean_filter``, ...).
    """

    def __init__(
        self,
        kind: str,
        message: str,
        *,
        row_index: int | None = None,
        stage: str | None = None,
    ) -> None:
        super().__init__(message)
        self.kind = kind
        self.message = message
        self.row_index = row_index
        self.stage = stage


class SourceFailure(Exception):
    """The shared input scan raised while producing a row.

    ``row_index`` is the zero-based index of the row that could not be
    produced, when the source knows it.
    """

    def __init__(self, message: str, *, row_index: int | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.row_index = row_index


@dataclass(frozen=True)
class RowError:
    """How one query reacted to one bad input row.

    ``action`` is ``"skipped"`` (query kept going, row excluded) or
    ``"aborted_query"`` (query's ``on_bad_row="fail"`` policy stopped it).
    The entry exists for both policies: a skipped row is reported, not
    silently subtracted from the query's input.
    """

    row_index: int
    reason: str
    action: str
    raw: str

    def as_dict(self) -> dict:
        return {
            "row_index": self.row_index,
            "reason": self.reason,
            "action": self.action,
            "raw": self.raw,
        }


@dataclass(frozen=True)
class QueryErrorInfo:
    """Machinery-level failure of a query (as opposed to a row-level error)."""

    kind: str  # "expression" | "bad_row" | "scan"
    message: str
    row_index: int | None
    stage: str | None  # "filter" | "aggregate" | "row_validation" | "scan"

    def as_dict(self) -> dict:
        return {
            "kind": self.kind,
            "message": self.message,
            "row_index": self.row_index,
            "stage": self.stage,
        }


def truncate_raw(raw: object, limit: int = 120) -> str:
    """Render a raw input row for an error report without keeping it huge."""
    text = repr(raw)
    if len(text) > limit:
        text = text[: limit - 3] + "..."
    return text
