"""A tiny, well-specified expression language.

Expressions are built from plain JSON-like structures (or ``Expr`` objects),
which makes them easy to serialize, hash for the compile cache, and keep
per-query isolated.

Literals
    ``5``, ``2.5``, ``"x"``, ``True``, ``None``

Columns
    ``{"col": "amount"}``  -- looked up in the current row; ``None`` if absent.

Binary ops (``+ - * / % == != < <= > >= and or``)::

    {"op": "add", "left": ..., "right": ...}

Unary ops (``neg``, ``not``)::

    {"op": "not", "arg": ...}

Aggregates (``sum count count_non_null count_distinct min max avg``)::

    {"agg": "sum", "arg": {"col": "amount"}}

Conditional::

    {"if": <cond>, "then": ..., "else": ...}

NULL tests are explicit predicates (not comparisons, which propagate NULL)::

    {"op": "is_null", "arg": <expr>}
    {"op": "is_not_null", "arg": <expr>}

**Null propagation** follows SQL intuition: arithmetic/comparison with NULL
yields NULL, boolean ``and``/``or`` use three-valued logic, ``count_non_null``
and ``count_distinct`` ignore NULLs, ``sum`` of no non-NULL values is 0,
``min``/``max``/``avg`` of no values is NULL.

**Errors are typed.**  Every malformed node raises :class:`ExprError` with a
stable ``kind``: a structural problem is found at compile time, a runtime
problem (division by zero, bad operand) carries the offending row index.
"""

from __future__ import annotations

from dataclasses import dataclass

from .errors import ExprError

AGGREGATES = ("sum", "count", "count_non_null", "count_distinct", "min", "max", "avg")

_BINOPS = {
    "add": "+",
    "sub": "-",
    "mul": "*",
    "div": "/",
    "mod": "%",
    "eq": "==",
    "ne": "!=",
    "lt": "<",
    "le": "<=",
    "gt": ">",
    "ge": ">=",
    "and": "and",
    "or": "or",
}
_UNOPS = {"neg": "-", "not": "not", "is_null": "is_null", "is_not_null": "is_not_null"}


@dataclass(frozen=True)
class Col:
    name: str


@dataclass(frozen=True)
class Lit:
    value: object


@dataclass(frozen=True)
class BinOp:
    op: str
    left: "Node"
    right: "Node"


@dataclass(frozen=True)
class UnOp:
    op: str
    arg: "Node"


@dataclass(frozen=True)
class Cond:
    cond: "Node"
    then: "Node"
    otherwise: "Node"


@dataclass(frozen=True)
class Agg:
    name: str
    arg: "Node"


Node = Col | Lit | BinOp | UnOp | Cond | Agg


class Expression:
    """A compiled expression: validated once, evaluated against rows."""

    __slots__ = ("root", "is_aggregate", "source")

    def __init__(self, root: Node, is_aggregate: bool, source: object) -> None:
        self.root = root
        self.is_aggregate = is_aggregate
        self.source = source

    def columns(self) -> set[str]:
        found: set[str] = set()
        _collect_columns(self.root, found)
        return found

    def evaluate_value(self, row: dict) -> object:
        """Evaluate against one row; may raise :class:`ExprError`."""
        return _eval_node(self.root, row)

    def passes(self, row: dict) -> bool:
        """Filter semantics: TRUE passes, FALSE and NULL do not.

        A non-boolean result is an expression error rather than a silent
        ``False`` -- otherwise a typo in the filter could quietly drop rows.
        """
        value = _eval_node(self.root, row)
        if value is None:
            return False
        if not isinstance(value, bool):
            raise ExprError(
                "non_boolean_filter",
                f"filter must evaluate to a boolean, got {_describe(value)}",
                stage="filter",
            )
        return value

    def accumulate(self, state: dict, row: dict) -> None:
        """Fold one row into a running aggregate state (mutates ``state``)."""
        _accumulate(self.root, state, row)

    def finalize(self, state: dict) -> object:
        return _finalize(self.root, state)


def compile_expression(spec: object) -> Expression:
    """Validate ``spec`` and return an :class:`Expression`.

    Raises :class:`ExprError` for any structural problem.  Semantic checks
    (label ``and``/``or`` on numbers) happen at evaluation time because the
    operand types are row-dependent.
    """
    if isinstance(spec, Expression):
        return spec
    root, is_aggregate = _build(spec, path="$")
    if is_aggregate:
        _validate_aggregate_tree(root)
    return Expression(root, is_aggregate, spec)


def _validate_aggregate_tree(node: Node) -> None:
    """An aggregate expression may combine aggregates, but columns may appear
    only *inside* one (``sum(x) / count(x)`` is fine; ``sum(x) + x`` is not)."""
    _check_aggregate_node(node, inside_aggregate=False)


def _check_aggregate_node(node: Node, *, inside_aggregate: bool) -> None:
    if isinstance(node, Agg):
        _check_aggregate_node(node.arg, inside_aggregate=True)
    elif isinstance(node, Col):
        if not inside_aggregate:
            raise ExprError(
                "column_outside_aggregate",
                f"column {node.name!r} is used outside an aggregate in an aggregate expression",
                stage="compile",
            )
    elif isinstance(node, BinOp):
        _check_aggregate_node(node.left, inside_aggregate=inside_aggregate)
        _check_aggregate_node(node.right, inside_aggregate=inside_aggregate)
    elif isinstance(node, UnOp):
        _check_aggregate_node(node.arg, inside_aggregate=inside_aggregate)
    elif isinstance(node, Cond):
        _check_aggregate_node(node.cond, inside_aggregate=inside_aggregate)
        _check_aggregate_node(node.then, inside_aggregate=inside_aggregate)
        _check_aggregate_node(node.otherwise, inside_aggregate=inside_aggregate)


def _build(spec: object, *, path: str) -> tuple[Node, bool]:
    if spec is None:
        return Lit(None), False
    if isinstance(spec, (bool, int, float, str)):
        return Lit(spec), False
    if isinstance(spec, Node):
        return _aggregate_of(spec, path)  # pre-built AST
    if not isinstance(spec, dict):
        raise ExprError(
            "bad_node",
            f"{path}: expected a mapping, literal, or node; got {type(spec).__name__}",
            stage="compile",
        )
    if "col" in spec:
        return _build_column(spec, path)
    if "op" in spec:
        return _build_op(spec, path)
    if "agg" in spec:
        return _build_agg(spec, path)
    if "if" in spec:
        return _build_cond(spec, path)
    raise ExprError(
        "unknown_node",
        f"{path}: unrecognized node {sorted(spec)!r}",
        stage="compile",
    )


def _build_column(spec: dict, path: str) -> tuple[Node, bool]:
    if "col" in spec and len(spec) != 1:
        raise ExprError(
            "bad_column",
            f"{path}: column node must be exactly {{'col': name}}, got keys {sorted(spec)!r}",
            stage="compile",
        )
    name = spec["col"]
    if not isinstance(name, str) or not name:
        raise ExprError(
            "bad_column",
            f"{path}: column name must be a non-empty string, got {name!r}",
            stage="compile",
        )
    return Col(name), False


def _build_op(spec: dict, path: str) -> tuple[Node, bool]:
    op = spec["op"]
    extra = set(spec) - {"op", "left", "right", "arg"}
    if extra:
        raise ExprError(
            "bad_node",
            f"{path}: operator node has unexpected keys {sorted(extra)!r}",
            stage="compile",
        )
    if op in _BINOPS:
        if "left" not in spec:
            raise ExprError("missing_operand", f"{path}: missing 'left' operand", stage="compile")
        if "right" not in spec:
            raise ExprError("missing_operand", f"{path}: missing 'right' operand", stage="compile")
        left, la = _build(spec["left"], path=path + ".left")
        right, ra = _build(spec["right"], path=path + ".right")
        return BinOp(op, left, right), (la or ra)
    if op in _UNOPS:
        if "arg" not in spec:
            raise ExprError("missing_operand", f"{path}: missing 'arg' operand", stage="compile")
        arg, aa = _build(spec["arg"], path=path + ".arg")
        return UnOp(op, arg), aa
    raise ExprError(
        "unknown_operator",
        f"{path}: unknown operator {op!r}; known: {sorted(_BINOPS | _UNOPS)}",
        stage="compile",
    )


def _build_agg(spec: dict, path: str) -> tuple[Node, bool]:
    name = spec["agg"]
    if not isinstance(name, str) or name not in AGGREGATES:
        raise ExprError(
            "unknown_aggregate",
            f"{path}: unknown aggregate {name!r}; known: {sorted(AGGREGATES)}",
            stage="compile",
        )
    if "arg" not in spec:
        raise ExprError("missing_operand", f"{path}: aggregate {name!r} needs 'arg'", stage="compile")
    arg, arg_is_agg = _build(spec["arg"], path=path + ".arg")
    if arg_is_agg:
        raise ExprError(
            "nested_aggregate",
            f"{path}: aggregate {name!r} cannot contain another aggregate",
            stage="compile",
        )
    return Agg(name, arg), True


def _build_cond(spec: dict, path: str) -> tuple[Node, bool]:
    for key in ("then", "else"):
        if key not in spec:
            raise ExprError(
                "missing_branch", f"{path}: conditional missing {key!r} branch", stage="compile"
            )
    cond, ca = _build(spec["if"], path=path + ".if")
    then, ta = _build(spec["then"], path=path + ".then")
    otherwise, oa = _build(spec["else"], path=path + ".else")
    return Cond(cond, then, otherwise), (ca or ta or oa)


def _aggregate_of(node: Node, path: str) -> tuple[Node, bool]:
    return node, isinstance(node, Agg)


def _collect_columns(node: Node, out: set[str]) -> None:
    if isinstance(node, Col):
        out.add(node.name)
    elif isinstance(node, BinOp):
        _collect_columns(node.left, out)
        _collect_columns(node.right, out)
    elif isinstance(node, UnOp):
        _collect_columns(node.arg, out)
    elif isinstance(node, Cond):
        _collect_columns(node.cond, out)
        _collect_columns(node.then, out)
        _collect_columns(node.otherwise, out)
    elif isinstance(node, Agg):
        _collect_columns(node.arg, out)


# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------


def _eval_node(node: Node, row: dict) -> object:
    typ = type(node)
    if typ is Col:
        return row.get(node.name)
    if typ is Lit:
        return node.value
    if typ is BinOp:
        return _eval_binop(node, row)
    if typ is UnOp:
        return _eval_unop(node, row)
    if typ is Cond:
        c = _eval_node(node.cond, row)
        if c is None:
            return None
        if not isinstance(c, bool):
            raise ExprError(
                "non_boolean_condition",
                f"conditional test must be boolean, got {_describe(c)}",
                stage="filter",
            )
        return _eval_node(node.then if c else node.otherwise, row)
    if typ is Agg:
        raise ExprError(
            "aggregate_outside_aggregation",
            f"aggregate {node.name!r} used where a scalar was expected",
            stage="filter",
        )
    raise ExprError("internal", f"cannot evaluate node {node!r}", stage="filter")  # pragma: no cover


def _eval_binop(node: BinOp, row: dict) -> object:
    op = node.op
    if op in ("and", "or"):
        return _eval_logic(op, node.left, node.right, row)
    left = _eval_node(node.left, row)
    right = _eval_node(node.right, row)
    return _apply_binop(op, left, right, stage="filter")


def _apply_binop(op: str, left: object, right: object, *, stage: str) -> object:
    """Shared semantics for scalar and aggregate-context operators."""
    if op in ("and", "or"):
        return _apply_logic(op, left, right, stage=stage)
    if left is None or right is None:
        return None
    if op == "add":
        if _is_str(left) and _is_str(right):
            return left + right
        if _are_numeric(left, right):
            return left + right
        raise ExprError(
            "type_error", f"+ needs two numbers or two strings, got {_pair(left, right)}", stage=stage
        )
    if op == "sub":
        _require_numeric(op, left, right, stage=stage)
        return left - right
    if op == "mul":
        _require_numeric(op, left, right, stage=stage)
        return left * right
    if op == "div":
        _require_numeric(op, left, right, stage=stage)
        if right == 0:
            raise ExprError("division_by_zero", "division by zero", stage=stage)
        return left / right
    if op == "mod":
        _require_numeric(op, left, right, stage=stage)
        if right == 0:
            raise ExprError("division_by_zero", "modulo by zero", stage=stage)
        return left % right
    if op in ("eq", "ne", "lt", "le", "gt", "ge"):
        return _compare(op, left, right, stage=stage)
    raise ExprError("unknown_operator", f"unknown operator {op!r}", stage=stage)  # pragma: no cover


def _eval_logic(op: str, left_node: Node, right_node: Node, row: dict) -> object:
    left = _eval_node(left_node, row)
    _require_logic_operand(op, left)
    if op == "and" and left is False:
        return False
    if op == "or" and left is True:
        return True
    right = _eval_node(right_node, row)
    _require_logic_operand(op, right)
    return _apply_logic(op, left, right, stage="filter")


def _apply_logic(op: str, left: object, right: object, *, stage: str) -> object:
    """SQL three-valued ``and``/``or`` over TRUE/FALSE/NULL."""
    _require_logic_operand(op, left, stage=stage)
    _require_logic_operand(op, right, stage=stage)
    if op == "and":
        if left is False or right is False:
            return False
        if left is None or right is None:
            return None
        return True
    if left is True or right is True:
        return True
    if left is None or right is None:
        return None
    return False


def _require_logic_operand(op: str, value: object, *, stage: str = "filter") -> None:
    if value is not None and not isinstance(value, bool):
        raise ExprError(
            "type_error", f"{op} needs booleans, got {_describe(value)}", stage=stage
        )


def _eval_unop(node: UnOp, row: dict) -> object:
    value = _eval_node(node.arg, row)
    if node.op == "is_null":
        return value is None
    if node.op == "is_not_null":
        return value is not None
    if value is None:
        return None
    if node.op == "neg":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ExprError("type_error", f"unary - needs a number, got {_describe(value)}", stage="filter")
        return -value
    if node.op == "not":
        if not isinstance(value, bool):
            raise ExprError("type_error", f"not needs a boolean, got {_describe(value)}", stage="filter")
        return not value
    raise ExprError("unknown_operator", f"unknown unary operator {node.op!r}", stage="filter")  # pragma: no cover


def _compare(op: str, left: object, right: object, *, stage: str = "filter") -> bool:
    if isinstance(left, bool) != isinstance(right, bool):
        raise ExprError(
            "type_error", f"cannot compare {_describe(left)} with {_describe(right)}", stage=stage
        )
    numeric = _are_numeric(left, right)
    if not (numeric or _is_str(left) and _is_str(right) or _both_bool(left, right)):
        raise ExprError(
            "type_error", f"cannot compare {_describe(left)} with {_describe(right)}", stage=stage
        )
    try:
        if op == "eq":
            return left == right
        if op == "ne":
            return left != right
        if op == "lt":
            return left < right
        if op == "le":
            return left <= right
        if op == "gt":
            return left > right
        if op == "ge":
            return left >= right
    except TypeError as exc:  # e.g. comparing NaN-adjacent weirdness
        raise ExprError("type_error", f"comparison failed: {exc}", stage=stage) from exc
    raise ExprError("unknown_operator", f"unknown comparison {op!r}", stage=stage)  # pragma: no cover


# --------------------------------------------------------------------------
# Aggregation
# --------------------------------------------------------------------------


def _accumulate(node: Node, state: dict, row: dict) -> None:
    """Fold one row into ``state`` for every aggregate under ``node``."""
    if isinstance(node, Agg):
        _aggregate_one(node, state, row)
    elif isinstance(node, BinOp):
        _accumulate(node.left, state, row)
        _accumulate(node.right, state, row)
    elif isinstance(node, UnOp):
        _accumulate(node.arg, state, row)
    elif isinstance(node, Cond):
        # Both branches are accumulated; finalize() selects at the end.
        _accumulate(node.cond, state, row)
        _accumulate(node.then, state, row)
        _accumulate(node.otherwise, state, row)
    elif isinstance(node, Col):
        raise ExprError(
            "column_outside_aggregate",
            f"column {node.name!r} is used outside an aggregate",
            stage="aggregate",
        )


def _aggregate_one(node: Agg, state: dict, row: dict) -> None:
    name = node.name
    key = ("agg", id(node))
    if name == "count":
        state[key] = state.get(key, 0) + 1
        return
    value = _eval_node(node.arg, row)
    if value is None:
        return  # every remaining aggregate ignores NULL
    if name == "count_non_null":
        state[key] = state.get(key, 0) + 1
    elif name == "count_distinct":
        buckets = state.setdefault(key, set())
        try:
            buckets.add(value)
        except TypeError:
            raise ExprError(
                "type_error", f"count_distinct cannot hash {_describe(value)}", stage="aggregate"
            )
    elif name == "sum":
        _require_numeric(name, value, 0, stage="aggregate")
        state[key] = state.get(key, 0) + value
    elif name in ("min", "max"):
        current = state.get(key)
        if current is None:
            state[key] = value
            return
        if not (
            _are_numeric(value, current)
            or _is_str(value) and _is_str(current)
            or _both_bool(value, current)
        ):
            raise ExprError(
                "type_error",
                f"{name} over mixed types: {_describe(current)} and {_describe(value)}",
                stage="aggregate",
            )
        state[key] = min(current, value) if name == "min" else max(current, value)
    elif name == "avg":
        _require_numeric(name, value, 0, stage="aggregate")
        total, count = state.get(key, (0, 0))
        state[key] = (total + value, count + 1)
    else:  # pragma: no cover - build already rejected this
        raise ExprError("unknown_aggregate", f"unknown aggregate {name!r}", stage="aggregate")


def _finalize(node: Node, state: dict) -> object:
    """Render the aggregate expression's final value from folded state."""
    if isinstance(node, Agg):
        key = ("agg", id(node))
        value = state.get(key)
        name = node.name
        if name in ("sum", "count", "count_non_null"):
            return value if value is not None else 0
        if name == "count_distinct":
            return len(value) if value is not None else 0
        if name == "avg":
            if not value:
                return None
            total, count = value
            return total / count
        if name in ("min", "max"):
            return value
        raise ExprError("unknown_aggregate", f"unknown aggregate {name!r}", stage="aggregate")  # pragma: no cover
    if isinstance(node, Lit):
        return node.value
    if isinstance(node, BinOp):
        return _combine_binop(node, state)
    if isinstance(node, UnOp):
        value = _finalize(node.arg, state)
        if node.op == "is_null":
            return value is None
        if node.op == "is_not_null":
            return value is not None
        if value is None:
            return None
        if node.op == "neg":
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ExprError("type_error", f"unary - needs a number, got {_describe(value)}", stage="aggregate")
            return -value
        if not isinstance(value, bool):
            raise ExprError("type_error", f"not needs a boolean, got {_describe(value)}", stage="aggregate")
        return not value
    if isinstance(node, Cond):
        test = _finalize(node.cond, state)
        if test is None:
            return None
        if not isinstance(test, bool):
            raise ExprError(
                "non_boolean_condition",
                f"conditional test must be boolean, got {_describe(test)}",
                stage="aggregate",
            )
        return _finalize(node.then if test else node.otherwise, state)
    if isinstance(node, Col):
        raise ExprError(
            "column_outside_aggregate",
            f"column {node.name!r} is used outside an aggregate",
            stage="aggregate",
        )
    raise ExprError("internal", f"cannot finalize node {node!r}", stage="aggregate")  # pragma: no cover


def _combine_binop(node: BinOp, state: dict) -> object:
    """Apply a binop to already-finalized operands (aggregate context)."""
    left = _finalize(node.left, state)
    right = _finalize(node.right, state)
    return _apply_binop(node.op, left, right, stage="aggregate")


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------


def _is_str(value: object) -> bool:
    return isinstance(value, str)


def _both_bool(a: object, b: object) -> bool:
    return isinstance(a, bool) and isinstance(b, bool)


def _are_numeric(a: object, b: object) -> bool:
    def ok(v: object) -> bool:
        return isinstance(v, (int, float)) and not isinstance(v, bool)

    return ok(a) and ok(b)


def _require_numeric(op: str, a: object, b: object, *, stage: str = "filter") -> None:
    if not _are_numeric(a, b):
        raise ExprError("type_error", f"{op} needs numbers, got {_pair(a, b)}", stage=stage)


def _describe(value: object) -> str:
    if value is None:
        return "NULL"
    return f"{type(value).__name__} {value!r}"


def _pair(a: object, b: object) -> str:
    return f"{_describe(a)} and {_describe(b)}"
