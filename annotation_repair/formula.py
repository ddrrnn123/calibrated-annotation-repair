"""Ranking formulas: a restricted expression language over the 27 features.

A formula is one Python expression, parsed and checked against a closed allowlist before it runs:
feature names, numeric constants, + - * / **, unary minus, a single comparison, and the functions
log1p, sqrt, abs, clip, minimum, maximum, where, rank and zscore. Imports, attributes, subscripts,
other calls, lambdas and comprehensions are refused. `rank` and `zscore` are computed over the rows
being ranked, so over the calibration candidates when scoring and over the whole pool when editing.
"""
from __future__ import annotations

import ast

import numpy as np

_BIN = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)
_CMP = (ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq)


def rank(x):
    """Percentile rank in [0, 1]; ties share their mean rank, so a constant maps to 0.5."""
    x = np.asarray(x, float)
    o = np.argsort(x, kind="mergesort")
    r = np.empty(len(x), float)
    r[o] = np.arange(len(x), dtype=float)
    _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    r = (np.bincount(inv, weights=r) / cnt)[inv]
    return r / max(len(x) - 1, 1)


def zscore(x):
    x = np.asarray(x, float)
    s = x.std()
    return (x - x.mean()) / (s if s > 0 else 1.0)


FUNCS = {
    "log1p": lambda x: np.log1p(np.maximum(np.asarray(x, float), -0.999999)),
    "sqrt": lambda x: np.sqrt(np.maximum(np.asarray(x, float), 0.0)),
    "abs": lambda x: np.abs(np.asarray(x, float)),
    "clip": lambda x, lo, hi: np.clip(np.asarray(x, float), lo, hi),
    "minimum": lambda a, b: np.minimum(np.asarray(a, float), np.asarray(b, float)),
    "maximum": lambda a, b: np.maximum(np.asarray(a, float), np.asarray(b, float)),
    "where": lambda c, a, b: np.where(np.asarray(c, bool), np.asarray(a, float), np.asarray(b, float)),
    "rank": rank,
    "zscore": zscore,
}


class FormulaError(ValueError):
    """The formula is refused or does not evaluate to finite values."""


def validate(expr: str, allowed) -> ast.Expression:
    if len(expr) > 2000:
        raise FormulaError(f"expression too long ({len(expr)} chars, limit 2000)")
    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except SyntaxError as e:
        raise FormulaError(f"not a valid Python expression: {e}") from None
    for node in ast.walk(tree):
        if isinstance(node, ast.Expression):
            continue
        if isinstance(node, ast.Constant):
            if not isinstance(node.value, (int, float)) or isinstance(node.value, bool):
                raise FormulaError(f"only numeric constants allowed, got {node.value!r}")
        elif isinstance(node, ast.Name):
            if node.id not in allowed and node.id not in FUNCS:
                raise FormulaError(f"unknown name '{node.id}'")
        elif isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in FUNCS:
                raise FormulaError("only direct calls to the allowed functions are permitted")
            if node.keywords:
                raise FormulaError("keyword arguments are not supported")
        elif isinstance(node, ast.BinOp):
            if not isinstance(node.op, _BIN):
                raise FormulaError(f"operator {type(node.op).__name__} not allowed")
        elif isinstance(node, ast.UnaryOp):
            if not isinstance(node.op, (ast.UAdd, ast.USub)):
                raise FormulaError(f"unary {type(node.op).__name__} not allowed")
        elif isinstance(node, ast.Compare):
            if len(node.ops) != 1 or not isinstance(node.ops[0], _CMP):
                raise FormulaError("only a single arithmetic comparison is allowed")
        elif isinstance(node, (ast.Load, ast.operator, ast.unaryop, ast.cmpop)):
            continue
        else:
            raise FormulaError(f"construct {type(node).__name__} is not allowed")
    return tree


def evaluate(expr: str, feats: dict, allowed=None) -> np.ndarray:
    """Evaluate a formula on a feature dict; raises FormulaError if it is refused, has the
    wrong shape or produces non-finite values."""
    allowed = frozenset(feats) if allowed is None else frozenset(allowed)
    tree = validate(expr, allowed)
    env = {k: np.asarray(v, float) for k, v in feats.items() if k in allowed}
    missing = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id in allowed} - set(env)
    if missing:
        raise FormulaError(f"formula needs features not supplied: {sorted(missing)}")
    n = len(next(iter(env.values()))) if env else 0
    with np.errstate(all="ignore"):
        out = eval(compile(tree, "<formula>", "eval"), {"__builtins__": {}}, {**FUNCS, **env})  # noqa: S307
    out = np.asarray(out, float)
    if out.ndim == 0:
        out = np.full(n, float(out))
    if out.shape != (n,):
        raise FormulaError(f"formula produced shape {out.shape}, expected ({n},)")
    if not np.isfinite(out).all():
        raise FormulaError(f"formula produced {int((~np.isfinite(out)).sum()):,} non-finite values of {n:,}")
    return out
