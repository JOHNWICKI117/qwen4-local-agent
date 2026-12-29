"""A local MCP calculator. Inputs select a fixed numerical operation, never Python code.

Run via .compute-venv/Scripts/python.exe -I -B -X utf8 python_compute.py.
This module deliberately has no evaluator, plugin hooks, user paths, URLs or shell.
"""
import json
import math
import os
import sys

# Keep an independent MCP worker small, even on a workstation with many cores.
for _key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"

MAX_LINE = 65536
METHODS = {
    "arithmetic": ("expression",),
    "stats": ("values",), "series": ("values",), "solve": ("values",),
    "cagr": ("values", "years"), "npv": ("values", "rate"), "irr": ("values",),
    "dcf": ("fcf", "years", "wacc", "terminal_growth", "growth"),
    "reverse_dcf": ("fcf", "years", "wacc", "terminal_growth", "target"),
}
NUMBER = {"type": "number", "minimum": -1e30, "maximum": 1e30}
TOOL = {
    "name": "python_compute",
    "description": (
        "实际运行受限本地 Python 验证数值，禁止代码和文件。四则运算用 arithmetic，expression 仅允许十进制数、空格、+-*/和括号。利率/增长率均用小数。"
        "反向DCF用 reverse_dcf(fcf=基期FCFF,target=企业价值,years=预测年数,wacc,terminal_growth)，"
        "金额单位相同，SciPy求隐含年增长率。正向dcf把target换成growth。"
        "其他运算传数字数组 values，stats 求和/均值/统计，series 逐期差额和增速，"
        "cagr 传[初值,末值]及years，npv 加rate，irr 求内部收益率，现金流含第0期。"
        "solve 传整数系数[a,b,c]解ax²+bx+c=0或[a,b]解ax+b=0。"
    ),
    "inputSchema": {
        "type": "object", "required": ["operation"], "additionalProperties": False,
        "properties": {
            "operation": {"type": "string", "enum": list(METHODS)},
            "expression": {"type": "string", "maxLength": 256},
            "values": {"type": "array", "items": NUMBER, "minItems": 1, "maxItems": 512},
            "years": {"type": "integer", "minimum": 1, "maximum": 50},
            **{k: NUMBER for k in ("fcf", "target", "growth", "wacc", "terminal_growth", "rate")},
        },
    },
    "annotations": {"readOnlyHint": True, "openWorldHint": False, "destructiveHint": False},
}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def number(x):
    check(type(x) in (int, float) and abs(x) <= 1e30, "Expected finite JSON numbers, absolute value <= 1e30.")
    return x


def validate(args):
    check(type(args) is dict, "Expected an argument object.")
    op = args.get("operation")
    check(type(op) is str and op in METHODS, "Choose an operation listed by python_compute.")
    check(set(args) == {"operation", *METHODS[op]}, "Pass only operation and " + ", ".join(METHODS[op]))
    for name in METHODS[op]:
        item = args[name]
        if name == "expression":
            check(type(item) is str, "expression must be an arithmetic string.")
        elif name == "values":
            cap = {"solve": 3, "series": 80, "irr": 51, "npv": 51, "cagr": 2}.get(op, 512)
            check(type(item) is list and 1 <= len(item) <= cap, f"Expected 1 to {cap} numbers in values.")
            for x in item:
                number(x)
        elif name == "years":
            check(type(item) is int and 1 <= item <= 50, "years must be an integer from 1 to 50.")
        else:
            number(item)
    return op


def brent(fn, low, high, scale):
    from scipy.optimize import brentq
    check(fn(low) <= 0 <= fn(high), f"No root in the allowed interval [{low}, {high}].")
    root = float(brentq(fn, low, high, maxiter=128, xtol=1e-14, rtol=1e-14))
    err = fn(root)
    check(abs(err) <= abs(scale) * 1e-9, "Numerically ill-conditioned result. Check inputs and units.")
    return root


def valuation(args, reverse):
    """Year-end FCFF, constant growth for N years, then a growing perpetuity."""
    base, n = args["fcf"], args["years"]
    wacc, g = args["wacc"], args["terminal_growth"]
    check(0 < wacc <= 1 and -1 < g and wacc - g >= 1e-7 and base > 0,
          "Use positive base FCFF, 0 < wacc <= 1 and -1 < terminal_growth < wacc, all rates decimal.")

    def pv(growth):
        ratio = (1 + growth) / (1 + wacc)
        first = math.fsum(base * ratio ** t for t in range(1, n + 1))
        terminal = base * ratio ** n * (1 + g) / (wacc - g)
        return first, terminal

    out = {"model": "year-end FCFF; constant growth then perpetuity; rates decimal", "inputs": args}
    if reverse:
        target = args["target"]
        check(target > 0, "target must be positive enterprise value, in the same units as FCFF.")
        growth = brent(lambda x: math.fsum(pv(x)) - target, -1, 10, target)
        out.update(engine="scipy.optimize.brentq", implied_growth=growth,
                   implied_growth_pct=growth * 100, residual=math.fsum(pv(growth)) - target)
    else:
        growth = args["growth"]
        check(-1 < growth <= 10, "Use -1 < growth <= 10, in decimal units.")
        out.update(engine="python.math.fsum")
    first, terminal = pv(growth)
    return dict(out, pv_forecast=first, pv_terminal=terminal, enterprise_value=first + terminal)


def arithmetic(expr):
    """Tiny grammar for signed decimals, four basic operations and parentheses."""
    from decimal import Decimal, localcontext, Underflow
    import re
    check(type(expr) is str and 0 < len(expr) <= 256, "Use a string of at most 256 characters.")
    tokens = re.findall(r"(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]{1,3})?|[+\-*/()]| +", expr)
    check("".join(tokens) == expr, "Only decimals, spaces, + - * / and parentheses are allowed.")
    tokens = [t for t in tokens if t.strip()]
    check(0 < len(tokens) <= 120, "Expected 1 to 120 arithmetic tokens.")
    items = iter(tokens)
    tok = next(items)

    def take():
        nonlocal tok
        current, tok = tok, next(items, None)
        return current

    def factor(depth):
        check(depth <= 16, "Too many parentheses.")
        sign = -1 if tok in ("+", "-") and take() == "-" else 1
        if tok == "(":
            take()
            value = total(depth + 1)
            check(take() == ")", "Missing closing parenthesis.")
        else:
            check(tok and tok[0] in ".0123456789" and len(tok) <= 34, "Expected a decimal number.")
            value = Decimal(take())
            check(value == 0 or -30 <= value.adjusted() <= 30, "Number out of range.")
        return sign * value

    def term(depth):
        acc = factor(depth)
        while tok in ("*", "/"):
            op = take()
            rhs = factor(depth)
            check(op != "/" or rhs != 0, "Division by zero.")
            acc = acc * rhs if op == "*" else acc / rhs
        return acc

    def total(depth):
        acc = term(depth)
        while tok in ("+", "-"):
            op = take()
            rhs = term(depth)
            acc = acc + rhs if op == "+" else acc - rhs
        return acc

    with localcontext() as ctx:
        ctx.prec, ctx.Emin, ctx.Emax = 34, -100, 100
        ctx.traps[Underflow] = True
        value = total(0)
        check(tok is None, "Unexpected arithmetic token.")
        return dict(engine="python.decimal", result=float(value), decimal=str(value))


def compute(args):
    op = validate(args)
    if op == "arithmetic":
        return arithmetic(args["expression"])
    if op in ("dcf", "reverse_dcf"):
        return valuation(args, op == "reverse_dcf")
    values = args["values"]
    if op == "solve":
        check(len(values) in (2, 3) and all(type(v) is int and abs(v) <= 10000 for v in values)
              and values[0] != 0, "Use 2 or 3 integer coefficients in descending order, each <= 10000 in magnitude.")
        import sympy as sp
        # Never let user text reach the symbolic parser. Degrees and coefficients are bounded.
        x = sp.Symbol("x")
        poly = sp.Poly.from_list(values, x)
        return {"engine": "sympy", "roots": [str(r) for r in poly.all_roots()]}
    if op == "series":
        import pandas as pd
        s = pd.Series(values, dtype="float64")

        def clean(nums):
            return [float(v) if math.isfinite(v) else None for v in nums]

        return {"engine": "pandas", "delta": clean(s.diff()), "growth_decimal": clean(s.pct_change(fill_method=None)),
                "note": "null denotes missing prior period or undefined change"}
    if op == "stats":
        import numpy as np
        v = np.asarray(values, dtype="float64")
        return dict(engine="numpy", n=len(v), sum=math.fsum(values), mean=float(v.mean()),
                    median=float(np.median(v)), min=float(v.min()), max=float(v.max()), std_population=float(v.std()))
    if op == "cagr":
        check(len(values) == 2 and values[0] > 0 and values[1] >= 0, "Use [positive start, nonnegative end].")
        return dict(engine="python.math", cagr=(values[1] / values[0]) ** (1 / args["years"]) - 1)
    check(len(values) >= 2, "Include the initial cash flow at period 0 and at least one later period.")

    def npv(rate):
        return math.fsum(c / (1 + rate) ** i for i, c in enumerate(values))

    if op == "npv":
        check(-0.99 <= args["rate"] <= 10, "rate must be a decimal from -0.99 to 10.")
        return dict(engine="python.math.fsum", npv=npv(args["rate"]))
    check(values[0] < 0 and min(values[1:]) >= 0 and max(values[1:]) > 0,
          "IRR requires a negative initial outlay followed by nonnegative inflows, at least one positive.")
    root = brent(lambda r: -npv(r), -0.99, 10, values[0])
    return dict(engine="scipy.optimize.brentq", irr=root, residual=npv(root))


def dispatch(method, params):
    if method == "initialize":
        return dict(protocolVersion=params.get("protocolVersion", "2025-06-18"), capabilities={"tools": {}},
                    serverInfo={"name": "restricted-python-compute", "version": "1.0"})
    if method == "tools/list":
        return {"tools": [TOOL]}
    if method == "ping":
        return {}
    if method != "tools/call":
        raise NotImplementedError
    try:
        check(params.get("name") == TOOL["name"], "Unknown calculation tool.")
        args = params.get("arguments")
        result = compute(args)
        raw = json.dumps(dict(operation=args["operation"], **result), allow_nan=False)
        return {"content": [{"type": "text", "text": raw}]}
    except (ValueError, TypeError, ArithmeticError, RuntimeError, ImportError) as exc:
        msg = str(exc)[:220] if type(exc) is ValueError else "Calculation failed. Check inputs and library availability."
        return {"isError": True, "content": [{"type": "text", "text": msg}]}


def main():
    source = sys.stdin.buffer
    while line := source.readline(MAX_LINE + 1):
        try:
            if len(line) > MAX_LINE:
                while line and not line.endswith(b"\n"):
                    line = source.readline(MAX_LINE + 1)
                raise ValueError()
            req = json.loads(line)
            if not isinstance(req, dict) or "id" not in req:
                continue
            reply = {"jsonrpc": "2.0", "id": req["id"]}
            params = req.get("params", {})
            if not isinstance(params, dict):
                raise ValueError()
            try:
                reply["result"] = dispatch(req.get("method"), params)
            except NotImplementedError:
                reply["error"] = {"code": -32601, "message": "Unknown method"}
        except (ValueError, RecursionError, TypeError):
            reply = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Malformed or oversized JSON"}}
        print(json.dumps(reply), flush=True)


if __name__ == "__main__":
    main()
