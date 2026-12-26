import json
import math
import re
import time
from functools import lru_cache
from pathlib import Path
import sympy as sp

EXAM_RULES = {
    "A": {"pos": 2.0, "neg": -0.5, "max_q": 20, "attempt_q": 15, "label": "Part A (15/20)"},
    "B": {"pos": 3.0, "neg": -0.75, "max_q": 40, "attempt_q": 25, "label": "Part B (25/40)"},
    "C": {"pos": 4.75, "neg": 0.0, "max_q": 60, "attempt_q": 20, "label": "Part C (20/60)"},
}

RESERVED_LOCALS = {
    "pi": sp.pi, "E": sp.E, "e": sp.E, "oo": sp.oo, "inf": sp.oo, "I": sp.I,
    "Eq": sp.Eq, "Function": sp.Function, "Derivative": sp.Derivative,
}
FUNCS = frozenset({
    "sin", "cos", "tan", "cot", "sec", "csc",
    "asin", "acos", "atan", "sinh", "cosh", "tanh",
    "exp", "log", "sqrt", "Abs", "oo", "factorial", "gamma", "binomial",
    "gcd", "lcm", "Eq", "Function", "Derivative",
})
TOKEN_RE = re.compile(r"\b[a-zA-Z_]\w*\b")
FORBIDDEN_EXPR_RE = re.compile(r"(__|import|eval|exec|open|os\.|sys\.|subprocess|lambda\s*:)", re.I)

UNICODE_MATH_REPLACEMENTS = (
    ("\u00d7", "*"), ("\u00f7", "/"), ("\u2212", "-"), ("\u221a", "sqrt"),
    ("\u03c0", "pi"), ("\u221e", "oo"), ("\u00b2", "**2"), ("\u00b3", "**3"),
    ("\u2260", "!="), ("\u2264", "<="), ("\u2265", ">="),
)

def normalize_math_text(expr_str: str) -> str:
    txt = (expr_str or "").replace("^", "**")
    for src, dst in UNICODE_MATH_REPLACEMENTS:
        txt = txt.replace(src, dst)
    return re.sub(r"\blambda\b", "lam", txt).strip()

@lru_cache(maxsize=65536)
def parse_math(expr_str: str):
    cleaned = normalize_math_text(expr_str)
    if not cleaned:
        raise ValueError("Empty math expression")
    if FORBIDDEN_EXPR_RE.search(cleaned):
        raise ValueError("Disallowed token in math expression")
    locals_map = dict(RESERVED_LOCALS)
    for tok in set(TOKEN_RE.findall(cleaned)):
        if tok not in FUNCS and tok not in locals_map:
            locals_map[tok] = sp.Symbol(tok)
    return sp.sympify(cleaned, locals=locals_map)

def validate_matrix(matrix_data, max_dim: int = 8) -> sp.Matrix:
    if not isinstance(matrix_data, list) or not matrix_data:
        raise ValueError("Missing matrix")
    rows = len(matrix_data)
    cols = len(matrix_data[0]) if isinstance(matrix_data[0], list) else 0
    if rows > max_dim or cols > max_dim or cols == 0:
        raise ValueError(f"Matrix exceeds max dimension {max_dim}x{max_dim}")
    for row in matrix_data:
        if not isinstance(row, list) or len(row) != cols:
            raise ValueError("Ragged matrix")
        for cell in row:
            if isinstance(cell, (int, float)) and not math.isfinite(float(cell)):
                raise ValueError("Non-finite matrix entry")
    return sp.Matrix(matrix_data)

def log_failure(fail_log: str, record: dict) -> None:
    try:
        record["ts"] = int(time.time())
        Path(fail_log).parent.mkdir(parents=True, exist_ok=True)
        with open(fail_log, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception:
        pass

def verify_claim(verifier: str, payload: dict, fail_log: str = "sympy_failures.jsonl", max_dim: int = 8) -> dict:
    v_type = (verifier or "").strip().lower()
    if v_type in {"proof", "conceptual", "theory", "none", "topology", "analysis", "algebra_proof", "geometry_proof", "logic"}:
        return {"ok": True, "mode": "proof_or_theory"}
    try:
        if v_type == "limit":
            v = parse_math(payload.get("var") or "x")
            pt = parse_math(payload.get("point") or "0")
            direction = payload.get("dir") if payload.get("dir") in {"+", "-", "+-"} else "+-"
            computed = sp.limit(parse_math(payload["lhs"]), v, pt, dir=direction)
            expected = parse_math(payload["rhs"])
            return {"ok": bool(computed == expected or sp.simplify(computed - expected) == 0), "computed": str(computed)}
        if v_type == "derivative":
            v = parse_math(payload.get("var") or "x")
            order = max(1, min(12, int(payload.get("order") or 1)))
            computed = sp.diff(parse_math(payload["lhs"]), v, order)
            expected = parse_math(payload["rhs"])
            return {"ok": bool(computed == expected or sp.simplify(computed - expected) == 0), "computed": str(computed)}
        if v_type == "integral":
            v = parse_math(payload.get("var") or "x")
            expr = parse_math(payload["lhs"])
            bounds = payload.get("bounds")
            if isinstance(bounds, list) and len(bounds) == 2:
                computed = sp.integrate(expr, (v, parse_math(str(bounds[0])), parse_math(str(bounds[1]))))
                expected = parse_math(payload["rhs"])
                ok = bool(computed == expected or sp.simplify(computed - expected) == 0)
            else:
                computed = sp.integrate(expr, v)
                expected = parse_math(payload["rhs"])
                ok = bool(sp.simplify(sp.diff(expected, v) - expr) == 0 or sp.simplify(computed - expected) == 0)
            return {"ok": ok, "computed": str(computed)}
        if v_type == "series":
            v = parse_math(payload.get("var") or "n")
            expr = parse_math(payload["lhs"])
            bounds = payload.get("bounds")
            computed = sp.summation(expr, (v, parse_math(str(bounds[0])), parse_math(str(bounds[1])))) if (isinstance(bounds, list) and len(bounds) == 2) else sp.summation(expr, (v, 1, sp.oo))
            expected = parse_math(payload["rhs"])
            return {"ok": bool(computed == expected or sp.simplify(computed - expected) == 0), "computed": str(computed)}
        if v_type == "equation":
            v = parse_math(payload.get("var") or "x")
            sols = sp.solve(sp.Eq(parse_math(payload["lhs"]), parse_math(payload["rhs"])), v)
            return {"ok": bool(len(sols) > 0), "computed": str(sols)}
        if v_type == "eigen":
            M = validate_matrix(payload.get("matrix"), max_dim)
            actual = {sp.simplify(k): int(v) for k, v in M.eigenvals().items()}
            claimed = {}
            for item in payload.get("eigenvalues") or []:
                val = sp.simplify(parse_math(str(item)))
                claimed[val] = claimed.get(val, 0) + 1
            return {"ok": actual == claimed, "actual": str(actual)}
        if v_type == "determinant":
            M = validate_matrix(payload.get("matrix"), max_dim)
            det_val = sp.det(M)
            expected = parse_math(payload["rhs"])
            return {"ok": bool(det_val == expected or sp.simplify(det_val - expected) == 0), "computed": str(det_val)}
        if v_type == "trace":
            M = validate_matrix(payload.get("matrix"), max_dim)
            tr_val = sp.trace(M)
            expected = parse_math(payload["rhs"])
            return {"ok": bool(tr_val == expected or sp.simplify(tr_val - expected) == 0), "computed": str(tr_val)}
        if v_type == "rank":
            M = validate_matrix(payload.get("matrix"), max_dim)
            return {"ok": M.rank() == int(sp.Integer(parse_math(payload["rhs"])))}
        if v_type == "mod":
            m = int(sp.Integer(parse_math(str(payload["modulus"]))))
            if m == 0:
                return {"ok": False, "error": "Modulus cannot be zero"}
            return {"ok": int(sp.Integer(parse_math(payload["lhs"])) % m) == int(sp.Integer(parse_math(payload["rhs"])) % m)}
        if v_type == "prime":
            n = int(sp.Integer(parse_math(payload["lhs"])))
            expected = str(payload["rhs"]).strip().lower() in {"true", "1", "yes", "prime"}
            return {"ok": sp.isprime(n) == expected}
        if v_type == "numeric":
            tol = float(payload.get("tol") or 1e-6)
            a, b = complex(sp.N(parse_math(payload["lhs"]))), complex(sp.N(parse_math(payload["rhs"])))
            return {"ok": bool(math.isfinite(a.real) and math.isfinite(a.imag) and abs(a - b) <= tol)}
        diff = sp.simplify(parse_math(payload["lhs"]) - parse_math(payload["rhs"]))
        return {"ok": bool(diff == 0), "residual": str(diff)}
    except Exception as exc:
        err = f"{type(exc).__name__}: {exc}"
        log_failure(fail_log, {"verifier": verifier, "error": err})
        return {"ok": False, "error": err}
