from __future__ import annotations

import ast
import math
import operator
import re
from typing import Any

_BINARY_OPS: dict[type[ast.AST], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS: dict[type[ast.AST], Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_SAFE_FUNCS: dict[str, Any] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sqrt": math.sqrt,
    "cbrt": lambda x: math.copysign(abs(x) ** (1.0 / 3.0), x),
    "pow": pow,
    "exp": math.exp,
    "log": math.log10,
    "log10": math.log10,
    "log2": math.log2,
    "ln": math.log,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "sind": lambda x: math.sin(math.radians(x)),
    "cosd": lambda x: math.cos(math.radians(x)),
    "tand": lambda x: math.tan(math.radians(x)),
    "floor": math.floor,
    "ceil": math.ceil,
    "factorial": math.factorial,
    "gcd": math.gcd,
    "lcm": math.lcm,
}

_SAFE_CONSTANTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
    "tau": math.tau,
}

_MAX_AST_NODES = 120
_MAX_EXPONENT = 1000
_MAX_FACTORIAL = 170

# Detect natural-language percentage phrases like "15% of 240"
_PERCENT_OF_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*%\s*of\s*(-?\d+(?:\.\d+)?)",
    re.IGNORECASE,
)
# Detect trailing percentage like "200 + 15%" or standalone "25%"
_PERCENT_NUM_RE = re.compile(r"(\d+(?:\.\d+)?)\s*%")

# Detect candidate math expressions inside user prompts
_MATH_INTENT_RE = re.compile(
    r"(?:calculate|compute|evaluate|solve|what\s+is|find|simplify|=)\s*[:?]?\s*(.+)",
    re.IGNORECASE,
)
_EXPRESSION_TOKEN_RE = re.compile(
    r"[0-9a-zA-Z_.,+\-*/^%()!\s√×÷π]+"
)


def _preprocess_expression(expr: str) -> str:
    """Normalize common human math notation into Python-parseable arithmetic."""
    s = (expr or "").strip()
    s = s.replace("×", "*").replace("÷", "/").replace("−", "-").replace("–", "-")
    s = s.replace("π", "pi").replace("√", "sqrt")
    # Convert implicit multiplication like 2(3+4), (2)(3), 3pi, 2sqrt(9)
    s = re.sub(r"(\d)\s*\(", r"\1*(", s)
    s = re.sub(r"\)\s*\(", r")*(", s)
    s = re.sub(r"\)\s*(\d)", r")*\1", s)
    s = re.sub(r"(\d)\s*(pi|e|tau|sqrt|sin|cos|tan|log|ln)\b", r"\1*\2", s, flags=re.IGNORECASE)
    # Convert "15% of 240" -> "(15/100)*240"
    s = _PERCENT_OF_RE.sub(r"((\1/100)*(\2))", s)
    # Convert "25%" -> "(25/100)"
    s = _PERCENT_NUM_RE.sub(r"(\1/100)", s)
    # Convert caret exponentiation ^ -> **
    s = s.replace("^", "**")
    # Convert simple factorial notation like 5! -> factorial(5)
    s = re.sub(r"\b(\d+)\s*!", r"factorial(\1)", s)
    # Strip thousands commas inside numbers e.g. 1,000 -> 1000
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)
    return s.strip()


def _eval_node(node: ast.AST) -> float | int:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value
        raise ValueError("Unsupported literal in math expression.")

    if isinstance(node, ast.Name):
        key = node.id.lower()
        if key in _SAFE_CONSTANTS:
            return _SAFE_CONSTANTS[key]
        raise ValueError(f"Unknown symbol: {node.id}")

    if isinstance(node, ast.UnaryOp):
        op_fn = _UNARY_OPS.get(type(node.op))
        if op_fn is None:
            raise ValueError("Unsupported unary operator.")
        return op_fn(_eval_node(node.operand))

    if isinstance(node, ast.BinOp):
        op_fn = _BINARY_OPS.get(type(node.op))
        if op_fn is None:
            raise ValueError("Unsupported binary operator.")
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > _MAX_EXPONENT:
            raise ValueError("Exponent exceeds safe limit.")
        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
            raise ZeroDivisionError("Division by zero.")
        return op_fn(left, right)

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise ValueError("Unsupported function call.")
        fn_name = node.func.id.lower()
        fn = _SAFE_FUNCS.get(fn_name)
        if fn is None:
            raise ValueError(f"Unsupported function: {node.func.id}")
        if node.keywords:
            raise ValueError("Keyword arguments are not supported.")
        args = [_eval_node(arg) for arg in node.args]
        if fn_name == "factorial":
            if len(args) != 1 or not isinstance(args[0], int) and not float(args[0]).is_integer():
                raise ValueError("factorial() requires a non-negative integer.")
            val_int = int(args[0])
            if val_int < 0 or val_int > _MAX_FACTORIAL:
                raise ValueError("factorial() argument out of safe range.")
            return fn(val_int)
        if fn_name in {"gcd", "lcm"}:
            return fn(*(int(a) for a in args))
        return fn(*args)

    raise ValueError(f"Unsupported syntax: {type(node).__name__}")


def format_number(value: float | int) -> str:
    """Format numeric results cleanly without floating-point noise."""
    if isinstance(value, bool):
        raise ValueError("Invalid numeric result.")
    if isinstance(value, int):
        return str(value)
    if math.isnan(value) or math.isinf(value):
        raise ValueError("Result is undefined or infinite.")
    if abs(value - round(value)) < 1e-11 and abs(value) < 1e15:
        return str(int(round(value)))
    rounded = round(value, 10)
    text = f"{rounded:.10f}".rstrip("0").rstrip(".")
    return "0" if text == "-0" else text


def safe_evaluate(expression: str) -> dict[str, Any]:
    """Safely evaluate a mathematical expression using Python's AST (no eval)."""
    cleaned = _preprocess_expression(expression)
    if not cleaned:
        raise ValueError("Empty expression.")

    tree = ast.parse(cleaned, mode="eval")
    node_count = sum(1 for _ in ast.walk(tree))
    if node_count > _MAX_AST_NODES:
        raise ValueError("Expression is too complex.")

    result = _eval_node(tree)
    formatted = format_number(result)
    return {
        "expression": expression.strip(),
        "normalized": cleaned,
        "result": formatted,
        "numeric": float(result) if not isinstance(result, int) else result,
    }


def extract_and_evaluate_prompt(prompt: str) -> list[dict[str, Any]]:
    """Detect deterministic math expressions in a user prompt and compute exact values."""
    text = (prompt or "").strip()
    if not text or len(text) > 300:
        return []

    candidates: list[str] = []

    # 1. Whole prompt looks like a pure math expression (e.g. "245 * 19 + sqrt(144)")
    stripped_q = text.rstrip("?=. ").strip()
    if re.search(r"[\d%]", stripped_q) and re.search(r"[+\-*/^%×÷()]|\b(?:sqrt|log|ln|sin|cos|tan|factorial|of)\b", stripped_q, re.I):
        candidates.append(stripped_q)

    # 2. Natural language prefix like "What is 15% of 240?" or "Calculate (45 + 15) * 3"
    m = _MATH_INTENT_RE.search(text)
    if m:
        tail = m.group(1).strip().rstrip("?.!").strip()
        # Trim trailing conversational filler like "please"
        tail = re.sub(r"\b(?:please|step by step|in detail)\b", "", tail, flags=re.I).strip()
        if tail:
            candidates.append(tail)

    # 3. Any explicit parenthesized or operator expression inside text
    for match in _EXPRESSION_TOKEN_RE.finditer(text):
        seg = match.group(0).strip().rstrip("?.!").strip()
        if len(seg) >= 3 and re.search(r"\d", seg) and re.search(r"[+\-*/^×÷%]|\bof\b", seg, re.I):
            candidates.append(seg)

    results: list[dict[str, Any]] = []
    seen_norm: set[str] = set()
    for cand in candidates:
        # Must contain at least one operator or math function (avoid evaluating bare numbers like "2026")
        if not re.search(r"[+\-*/^×÷%!]|sqrt|sin|cos|tan|log|ln|cbrt|factorial|\bof\b", cand, re.I):
            continue
        try:
            evaluated = safe_evaluate(cand)
        except Exception:
            continue
        if evaluated["normalized"] in seen_norm:
            continue
        # Skip trivial single-number expressions
        if evaluated["normalized"] == evaluated["result"]:
            continue
        seen_norm.add(evaluated["normalized"])
        results.append(evaluated)
        if len(results) >= 3:
            break

    return results


def build_math_user_context(calculations: list[dict[str, Any]], user_question: str) -> str:
    """Provide verified exact calculation results to the LLM so 2B models don't miscalculate."""
    if not calculations:
        return user_question
    lines = [
        f"- {item['expression']} = {item['result']}"
        for item in calculations
    ]
    return (
        "Verified exact offline calculator results (use these exact values, "
        "explain clearly in plain readable steps, and avoid raw unclosed LaTeX symbols):\n"
        + "\n".join(lines)
        + f"\n\nUser Question: {user_question}"
    )
