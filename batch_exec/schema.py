"""Shared input schema and the notion of a *bad row*.

A :class:`Schema` describes the shared scan's columns.  A row is validated
once, up front, by the engine: if it fails, it is a **bad row**.  Every query
is told about it through its own ``on_bad_row`` policy.  Bad rows are never
handed to expressions, so they cannot make one query's expression error
masquerade as another's -- and they can never vanish silently.
"""

from __future__ import annotations

from dataclasses import dataclass


class BadRow(Exception):
    """A produced row does not conform to the shared schema."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class Schema:
    columns: tuple[str, ...]
    # Optional type per column: "int" | "float" | "str" | "bool" | None (any).
    types: dict[str, str | None]

    def __post_init__(self) -> None:
        if isinstance(self.columns, list):  # convenience for callers
            object.__setattr__(self, "columns", tuple(self.columns))
        unknown = set(self.types) - set(self.columns)
        if unknown:
            raise ValueError(f"schema types name unknown columns: {sorted(unknown)}")

    @classmethod
    def infer(cls, rows: list[dict]) -> "Schema":
        """Best-effort schema from the first rows; conflicting means 'any'."""
        columns: list[str] = []
        seen: set[str] = set()
        for row in rows:
            for key in row:
                if key not in seen:
                    seen.add(key)
                    columns.append(key)
        types: dict[str, str | None] = {}
        for col in columns:
            kinds = set()
            for row in rows:
                if col not in row:
                    continue
                kinds.add(_type_name(row[col]))
            if len(kinds) == 1:
                types[col] = next(iter(kinds))
            else:
                types[col] = None
        return cls(tuple(columns), types)

    def validate(self, row: object) -> BadRow | None:
        """Return a :class:`BadRow` describing the first problem, or ``None``."""
        if not isinstance(row, dict):
            return BadRow(f"row is not a mapping (got {type(row).__name__})")
        missing = [c for c in self.columns if c not in row]
        if missing:
            return BadRow(f"missing column(s): {', '.join(missing)}")
        extra = [k for k in row if k not in self.types]
        if extra:
            return BadRow(f"unexpected column(s): {', '.join(sorted(map(str, extra)))}")
        for col, expected in self.types.items():
            if expected is None:
                continue
            value = row[col]
            if value is None:
                continue  # NULLs are first-class, checked by expressions
            if not _matches(value, expected):
                return BadRow(
                    f"column {col!r} expected {expected}, got {_type_name(value)}"
                )
        return None


def _type_name(value: object) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        return "int"
    if isinstance(value, float):
        return "float"
    if isinstance(value, str):
        return "str"
    return type(value).__name__


def _matches(value: object, expected: str) -> bool:
    if expected == "int":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "float":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "str":
        return isinstance(value, str)
    if expected == "bool":
        return isinstance(value, bool)
    if expected == "any":
        return True
    raise ValueError(f"unknown column type {expected!r}")
