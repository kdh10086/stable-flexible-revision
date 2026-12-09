"""Math task support (MATH-lighteval train + MATH-500 test): dataset splitting with
strict leakage assertions, prompt formatting, LaTeX/SymPy equivalence grading, and
prefix-free gold answer variants for exact-complement scoring.
"""
import json
import math
import os
import random
import re
from collections import Counter
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

from sfr.reward import split_response

MATH_INSTRUCTION = (
    "You will be given a math problem. Your goal is to solve it carefully step by step "
    "and provide the correct final answer. First, think through the problem and then provide "
    "the answer. The thinking process should be enclosed within <think>...</think> tags. "
    "The final answer should be enclosed within <answer>...</answer> tags. "
    "An example of such a trajectory is: <think> [thinking process here] </think> <answer> "
    "[final answer here] </answer>. Within the <answer></answer> tags, print only the final "
    "mathematical answer (a simplified number, fraction, expression, tuple, or LaTeX formula) "
    "with no extra explanation. Solve the following math problem:"
)

_TRANSFORMS = standard_transformations + (
    implicit_multiplication_application,
    convert_xor,
)

_SYMPY_LOCALS = {
    "pi": sp.pi,
    "oo": sp.oo,
    "inf": sp.oo,
    "e": sp.E,
    "E": sp.E,
    "sqrt": sp.sqrt,
    "sin": sp.sin,
    "cos": sp.cos,
    "tan": sp.tan,
    "cot": sp.cot,
    "sec": sp.sec,
    "csc": sp.csc,
    "arcsin": sp.asin,
    "arccos": sp.acos,
    "arctan": sp.atan,
    "asin": sp.asin,
    "acos": sp.acos,
    "atan": sp.atan,
    "ln": sp.log,
    "log": sp.log,
    "exp": sp.exp,
    "abs": sp.Abs,
    "Abs": sp.Abs,
    "binomial": sp.binomial,
    "factorial": sp.factorial,
    "Rational": sp.Rational,
    "gcd": sp.gcd,
    "lcm": sp.lcm,
}

_UNIT_TAIL_RE = re.compile(
    r"(?:\s*(?:\\text|\\mathrm|\\mbox|\\operatorname)\s*\{[^}]*\})+\s*$"
)
_PLAIN_UNIT_RE = re.compile(
    r"\s+(?:degrees?|deg|radians?|rad|cm|mm|m|km|in|inch(?:es)?|ft|feet|foot|yd|yards?|"
    r"mi|miles?|units?|sq\.?\s*units?|square\s+units?|cubic\s+units?|dollars?|cents?|"
    r"hours?|hrs?|minutes?|mins?|seconds?|secs?|days?|weeks?|years?|ways?|people|students?)\.?$",
    re.I,
)


def math_user_message(question: str) -> str:
    return f"{MATH_INSTRUCTION}\n{question.strip()}"


def math_chat_prompt(tokenizer, question: str) -> str:
    """Qwen3 chat template with thinking enabled."""
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": math_user_message(question)}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True,
    )


def extract_last_boxed(text: str) -> Optional[str]:
    """Extract content of the last balanced \\boxed{...} (or \\fbox{...}) in `text`."""
    if not text:
        return None
    idx = text.rfind("\\boxed")
    if idx < 0:
        idx = text.rfind("\\fbox")
    if idx < 0:
        return None
    # Skip command name
    m = re.match(r"\\(?:boxed|fbox)\s*", text[idx:])
    if not m:
        return None
    i = idx + m.end()
    if i >= len(text):
        return None
    if text[i] != "{":
        # Shorthand e.g. \boxed 5
        m2 = re.match(r"(\S+)", text[i:])
        return m2.group(1).strip() if m2 else None
    depth = 0
    start = i + 1
    for j in range(i, len(text)):
        ch = text[j]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:j].strip()
    return None


def _strip_outer_wrappers(s: str) -> str:
    s = s.strip()
    boxed = extract_last_boxed(s)
    if boxed is not None:
        s = boxed.strip()
    # Strip math delimiters $, $$, \(...\), \[...\]
    changed = True
    while changed and s:
        changed = False
        for l, r in (("$$", "$$"), ("$", "$"), ("\\(", "\\)"), ("\\[", "\\]")):
            if s.startswith(l) and s.endswith(r) and len(s) >= len(l) + len(r):
                s = s[len(l): len(s) - len(r)].strip()
                changed = True
    # Strip trailing period/semicolon outside braces
    s = re.sub(r"[.;]+\s*$", "", s).strip()
    return s


def _read_brace_arg(s: str, pos: int) -> Tuple[str, int]:
    """Read a LaTeX argument starting at `pos`: either `{...}` or a single token/digit."""
    n = len(s)
    while pos < n and s[pos].isspace():
        pos += 1
    if pos >= n:
        return "", pos
    if s[pos] == "{":
        depth = 0
        start = pos + 1
        for j in range(pos, n):
            if s[j] == "{":
                depth += 1
            elif s[j] == "}":
                depth -= 1
                if depth == 0:
                    return s[start:j], j + 1
        return s[start:], n
    if s[pos] == "\\":
        m = re.match(r"\\[a-zA-Z]+", s[pos:])
        if m:
            return m.group(0), pos + m.end()
    return s[pos], pos + 1


def _replace_fracs(s: str) -> str:
    """Convert \\frac{a}{b}, \\dfrac{a}{b}, \\tfrac{a}{b}, \\frac12 to ((a)/(b))."""
    s = re.sub(r"\\(?:d|t|c)?frac\b", r"\\frac", s)
    # Also handle \frac12 without word boundary before digit
    s = re.sub(r"\\(?:d|t|c)?frac(?=[0-9{])", r"\\frac", s)
    out = []
    i = 0
    n = len(s)
    while i < n:
        if s.startswith("\\frac", i) and (i + 5 == n or not s[i + 5].isalpha()):
            num, j = _read_brace_arg(s, i + 5)
            den, k = _read_brace_arg(s, j)
            num_r = _replace_fracs(num)
            den_r = _replace_fracs(den)
            # Check for mixed number immediately preceding: e.g. 3\frac{1}{2}
            # Only if previous emitted char is a digit and preceded by start/space/sign/(
            prev = "".join(out)
            m_mix = re.search(r"(^|[\s(+-])(\d+)$", prev)
            if m_mix and re.fullmatch(r"\s*\d+\s*", num_r) and re.fullmatch(r"\s*\d+\s*", den_r):
                out.append(f"+(({num_r})/({den_r}))")
                # Wrap the whole integer + frac if preceded by minus sign
                if m_mix.group(1) == "-":
                    # Rewrite `-3\frac{1}{2}` -> `-(3+((1)/(2)))`
                    joined = "".join(out)
                    cut = len(prev) - len(m_mix.group(2))
                    out = [joined[:cut] + "(" + joined[cut:] + ")"]
            else:
                out.append(f"(({num_r})/({den_r}))")
            i = k
        else:
            out.append(s[i])
            i += 1
    return "".join(out)


def _replace_binom(s: str) -> str:
    s = re.sub(r"\\(?:d|t)?binom\b", r"\\binom", s)
    out, i, n = [], 0, len(s)
    while i < n:
        if s.startswith("\\binom", i) and (i + 6 == n or not s[i + 6].isalpha()):
            a, j = _read_brace_arg(s, i + 6)
            b, k = _read_brace_arg(s, j)
            out.append(f"binomial({_replace_binom(a)},{_replace_binom(b)})")
            i = k
        else:
            out.append(s[i])
            i += 1
    return "".join(out)


def _replace_sqrt(s: str) -> str:
    out, i, n = [], 0, len(s)
    while i < n:
        if s.startswith("\\sqrt", i) and (i + 5 == n or not s[i + 5].isalpha()):
            j = i + 5
            while j < n and s[j].isspace():
                j += 1
            root_deg = None
            if j < n and s[j] == "[":
                end_b = s.find("]", j + 1)
                if end_b > 0:
                    root_deg = s[j + 1: end_b].strip()
                    j = end_b + 1
            arg, k = _read_brace_arg(s, j)
            arg_r = _replace_sqrt(arg)
            if root_deg:
                out.append(f"(({arg_r})**(1/({root_deg})))")
            else:
                out.append(f"sqrt({arg_r})")
            i = k
        else:
            out.append(s[i])
            i += 1
    return "".join(out)


def _replace_base_log(s: str) -> str:
    """Convert \\log_{b}(x) or \\log_b x to (log(x)/log(b))."""
    out, i, n = [], 0, len(s)
    while i < n:
        if s.startswith("\\log_", i):
            base, j = _read_brace_arg(s, i + 5)
            while j < n and s[j].isspace():
                j += 1
            if j < n and s[j] == "(":
                depth = 0
                for k in range(j, n):
                    if s[k] == "(":
                        depth += 1
                    elif s[k] == ")":
                        depth -= 1
                        if depth == 0:
                            arg = s[j + 1: k]
                            out.append(f"(log({arg})/log({base}))")
                            i = k + 1
                            break
                else:
                    out.append(s[i])
                    i += 1
            else:
                arg, k = _read_brace_arg(s, j)
                out.append(f"(log({arg})/log({base}))")
                i = k
        else:
            out.append(s[i])
            i += 1
    return "".join(out)


def _replace_abs(s: str) -> str:
    s = s.replace("\\lvert", "|").replace("\\rvert", "|").replace("\\left|", "|").replace("\\right|", "|")
    # Simple non-nested |...| -> Abs(...)
    while "|" in s:
        m = re.search(r"\|([^|]+)\|", s)
        if not m:
            break
        s = s[:m.start()] + f"Abs({m.group(1)})" + s[m.end():]
    return s


def _strip_thousands_commas(s: str) -> str:
    """Remove thousands separators like 1,000 or 12,345,678 without breaking tuples like (1, 2)."""
    return re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", s)


def _clean_latex(s: str) -> str:
    s = _strip_outer_wrappers(s)
    # Remove decorative sizing / spacing commands
    s = re.sub(r"\\(?:left|right|bigl|bigr|Bigl|Bigr|biggl|biggr|Biggl|Biggr|big|Big|displaystyle|textstyle|scriptstyle)\b", "", s)
    s = re.sub(r"\\(?:,|;|!|:|\s|quad|qquad)", " ", s)
    # Remove degree markers and currency signs
    s = re.sub(r"\^\s*\{\s*\\circ\s*\}", "", s)
    s = re.sub(r"\^\s*\\circ", "", s)
    s = s.replace("\\circ", "").replace("°", "")
    s = s.replace("\\$", "")
    # Remove trailing \text{units} if there is a number/expression before it
    m_ut = _UNIT_TAIL_RE.search(s)
    if m_ut and s[:m_ut.start()].strip():
        s = s[:m_ut.start()].strip()
    # Unwrap \text{...}, \mathrm{...}, \textbf{...}, \mathbf{...}, \mbox{...}
    for _ in range(3):
        s_new = re.sub(r"\\(?:text|mathrm|textbf|mathbf|mathit|mbox|operatorname)\s*\{([^{}]*)\}", r"\1", s)
        if s_new == s:
            break
        s = s_new
    # Strip trailing plain-text units when preceded by a numeric/math expression
    if re.search(r"\d", s):
        s = _PLAIN_UNIT_RE.sub("", s).strip()
    # Replace unicode minus/times/pi/le/ge
    s = (
        s.replace("−", "-")
        .replace("–", "-")
        .replace("×", "*")
        .replace("÷", "/")
        .replace("π", "\\pi")
        .replace("∞", "\\infty")
        .replace("≤", "\\le")
        .replace("≥", "\\ge")
    )
    # Strip leading variable assignment if single short lhs (caller decides when gold lacks =)
    return " ".join(s.split()).strip()


def normalize_math_str(s: str) -> str:
    """Canonical string normalization for fast exact-match comparison."""
    s = _clean_latex(s)
    s = re.sub(r"\\(?:d|t|c)?frac\b", r"\\frac", s)
    s = _strip_thousands_commas(s)
    s = s.replace(" ", "")
    return s.lower()


def _latex_to_sympy_str(s: str) -> str:
    s = _clean_latex(s)
    s = _strip_thousands_commas(s)
    # Handle percent at end: e.g. 50\% -> (50/100) only handled by caller; strip \% here
    s = s.replace("\\%", "").replace("%", "")
    s = _replace_base_log(s)
    s = _replace_fracs(s)
    s = _replace_binom(s)
    s = _replace_sqrt(s)
    s = _replace_abs(s)
    # Operators & constants
    s = s.replace("\\cdot", "*").replace("\\times", "*").replace("\\div", "/")
    s = re.sub(r"\\infty\b", "oo", s)
    s = re.sub(r"\\pi\b", "pi", s)
    for fn in ("sin", "cos", "tan", "cot", "sec", "csc", "arcsin", "arccos", "arctan", "ln", "log", "exp"):
        s = re.sub(rf"\\{fn}\b", fn, s)
    # Convert trig powers like sin^2(x) -> (sin(x))**2 or sin^2 x
    s = re.sub(r"\b(sin|cos|tan|cot|sec|csc)\s*\^\s*\{?(\d+)\}?\s*\(([^()]+)\)", r"(\1(\3)**\2)", s)
    # Convert braces to parens for exponents/grouping
    s = s.replace("{", "(").replace("}", ")")
    # Replace factorial: n! -> factorial(n) for simple ints/vars
    s = re.sub(r"(\d+)\s*!", r"factorial(\1)", s)
    # Function application without parens: e.g. cot x -> cot(x), sin pi/2 -> sin(pi/2)
    s = re.sub(r"\b(sin|cos|tan|cot|sec|csc|ln|log)\s+([a-zA-Z])\b", r"\1(\2)", s)
    return s.strip()


def _to_sympy(s: str, imag_i: bool = True) -> Optional[sp.Expr]:
    if not s or len(s) > 250:
        return None
    expr_s = _latex_to_sympy_str(s)
    if not expr_s or len(expr_s) > 300:
        return None
    # Reject absurd exponents that could hang SymPy
    if re.search(r"(\*\*|\^)\s*\(?\s*\d{4,}", expr_s):
        return None
    loc = dict(_SYMPY_LOCALS)
    if imag_i:
        loc["i"] = sp.I
    try:
        expr = parse_expr(expr_s, local_dict=loc, transformations=_TRANSFORMS, evaluate=True)
        if isinstance(expr, sp.Basic):
            return expr
    except Exception:
        return None
    return None


def _sympy_equal(e1: sp.Expr, e2: sp.Expr, tol: float = 1e-6) -> bool:
    if e1 == e2:
        return True
    try:
        diff = sp.simplify(e1 - e2)
        if diff == 0:
            return True
    except Exception:
        pass
    try:
        # Try numerical evaluation if no free symbols
        if not e1.free_symbols and not e2.free_symbols:
            v1 = complex(e1.evalf(30))
            v2 = complex(e2.evalf(30))
            if math.isfinite(v1.real) and math.isfinite(v1.imag) and math.isfinite(v2.real) and math.isfinite(v2.imag):
                denom = max(1.0, abs(v1), abs(v2))
                if abs(v1 - v2) <= tol * denom:
                    return True
        else:
            # Random numerical probing on shared free symbols for polynomial/trig identities
            syms = sorted(e1.free_symbols | e2.free_symbols, key=lambda x: x.name)
            if len(syms) <= 4 and e1.free_symbols == e2.free_symbols:
                rng = random.Random(42)
                ok = 0
                for _ in range(5):
                    subs = {sym: rng.uniform(1.13, 3.71) for sym in syms}
                    v1 = complex(e1.subs(subs).evalf())
                    v2 = complex(e2.subs(subs).evalf())
                    if not (math.isfinite(v1.real) and math.isfinite(v2.real)):
                        return False
                    denom = max(1.0, abs(v1), abs(v2))
                    if abs(v1 - v2) > 1e-5 * denom:
                        return False
                    ok += 1
                if ok == 5:
                    return True
    except Exception:
        pass
    return False


def _split_top_level(s: str, sep: str = ",") -> List[str]:
    parts, cur, depth_p, depth_b, depth_c = [], [], 0, 0, 0
    i, n = 0, len(s)
    while i < n:
        ch = s[i]
        if ch == "(":
            depth_p += 1
        elif ch == ")":
            depth_p = max(0, depth_p - 1)
        elif ch == "[":
            depth_b += 1
        elif ch == "]":
            depth_b = max(0, depth_b - 1)
        elif ch == "{":
            depth_c += 1
        elif ch == "}":
            depth_c = max(0, depth_c - 1)
        if depth_p == 0 and depth_b == 0 and depth_c == 0 and s.startswith(sep, i):
            parts.append("".join(cur).strip())
            cur = []
            i += len(sep)
            continue
        cur.append(ch)
        i += 1
    parts.append("".join(cur).strip())
    return parts


def _parse_matrix(s: str) -> Optional[List[List[str]]]:
    m = re.fullmatch(r"\\begin\{[pbvBV]?matrix\}(.*)\\end\{[pbvBV]?matrix\}", s.strip(), re.S)
    if not m:
        return None
    body = m.group(1).strip()
    rows = [r.strip() for r in re.split(r"\\\\", body) if r.strip()]
    return [[c.strip() for c in r.split("&")] for r in rows]


def _normalize_ineq_ops(s: str) -> str:
    s = re.sub(r"\\leq\b|\\le\b", "<=", s)
    s = re.sub(r"\\geq\b|\\ge\b", ">=", s)
    s = re.sub(r"\\neq\b|\\ne\b", "!=", s)
    return s


def _compare_relation(p: str, g: str) -> Optional[bool]:
    p_n = _normalize_ineq_ops(p)
    g_n = _normalize_ineq_ops(g)
    op_re = re.compile(r"(<=|>=|!=|<|>|=)")
    pm = op_re.split(p_n)
    gm = op_re.split(g_n)
    if len(pm) != 3 or len(gm) != 3:
        return None
    p_l, p_op, p_r = pm[0].strip(), pm[1], pm[2].strip()
    g_l, g_op, g_r = gm[0].strip(), gm[1], gm[2].strip()
    flip = {"<": ">", ">": "<", "<=": ">=", ">=": "<=", "=": "=", "!=": "!="}
    el1, er1 = _to_sympy(p_l), _to_sympy(p_r)
    el2, er2 = _to_sympy(g_l), _to_sympy(g_r)
    if None in (el1, er1, el2, er2):
        return None
    d1 = el1 - er1
    d2 = el2 - er2
    if p_op == g_op:
        # Check d1 == c * d2 for c > 0 (or c != 0 for = / !=)
        if _sympy_equal(d1, d2):
            return True
        if p_op in ("=", "!=") and _sympy_equal(d1, -d2):
            return True
        try:
            ratio = sp.simplify(d1 / d2)
            if not ratio.free_symbols and ratio.is_real:
                rval = float(ratio.evalf())
                if p_op in ("=", "!=") and abs(rval) > 1e-9:
                    return True
                if rval > 1e-9:
                    return True
        except Exception:
            pass
    if flip.get(p_op) == g_op:
        if _sympy_equal(d1, -d2):
            return True
        try:
            ratio = sp.simplify(d1 / (-d2))
            if not ratio.free_symbols and ratio.is_real and float(ratio.evalf()) > 1e-9:
                return True
        except Exception:
            pass
    return False


def math_is_correct(pred: Optional[str], gold: str, _depth: int = 0) -> bool:
    """Check mathematical equivalence between predicted and gold answer strings."""
    if pred is None or gold is None or _depth > 3:
        return False
    p_raw = _clean_latex(pred)
    g_raw = _clean_latex(gold)
    if not p_raw or not g_raw:
        return False

    # Fast normalized exact match
    if normalize_math_str(p_raw) == normalize_math_str(g_raw):
        return True

    # Strip leading `x = ` from prediction if gold has no relation operator
    if not re.search(r"[=<>]|\\le|\\ge", g_raw):
        m_eq = re.match(r"^[a-zA-Z](?:_\w+)?\s*=\s*(.+)$", p_raw)
        if m_eq:
            if math_is_correct(m_eq.group(1), g_raw, _depth + 1):
                return True

    # Matrix comparison
    mp, mg = _parse_matrix(p_raw), _parse_matrix(g_raw)
    if mp is not None and mg is not None:
        if len(mp) != len(mg):
            return False
        return all(
            len(rp) == len(rg) and all(math_is_correct(cp, cg, _depth + 1) for cp, cg in zip(rp, rg))
            for rp, rg in zip(mp, mg)
        )

    # Intervals / ordered tuples: (a, b), [a, b], (a, b], [a, b), {a, b}
    if (
        len(p_raw) >= 2 and len(g_raw) >= 2
        and p_raw[0] in "([{" and p_raw[-1] in ")]}"
        and g_raw[0] in "([{" and g_raw[-1] in ")]}"
    ):
        if p_raw[0] == g_raw[0] and p_raw[-1] == g_raw[-1]:
            p_parts = _split_top_level(p_raw[1:-1], ",")
            g_parts = _split_top_level(g_raw[1:-1], ",")
            if len(p_parts) == len(g_parts) and len(p_parts) >= 2:
                if p_raw[0] == "{":
                    # Unordered set
                    used = [False] * len(g_parts)
                    for pp in p_parts:
                        matched = False
                        for j, gp in enumerate(g_parts):
                            if not used[j] and math_is_correct(pp, gp, _depth + 1):
                                used[j] = True
                                matched = True
                                break
                        if not matched:
                            return False
                    return True
                return all(math_is_correct(pp, gp, _depth + 1) for pp, gp in zip(p_parts, g_parts))

    # \pm expansion (e.g. 1 \pm \sqrt{19} vs 1+\sqrt{19}, 1-\sqrt{19})
    if "\\pm" in p_raw or "\\pm" in g_raw:
        def expand_pm(s):
            if "\\pm" not in s:
                return _split_top_level(_strip_thousands_commas(s), ",")
            return [s.replace("\\pm", "+", 1), s.replace("\\pm", "-", 1)]
        p_set, g_set = expand_pm(p_raw), expand_pm(g_raw)
        if len(p_set) == len(g_set) and len(p_set) >= 2:
            used = [False] * len(g_set)
            for pp in p_set:
                found = False
                for j, gp in enumerate(g_set):
                    if not used[j] and math_is_correct(pp, gp, _depth + 1):
                        used[j] = True
                        found = True
                        break
                if not found:
                    return False
            return True

    # Comma-separated multiple answers (without enclosing brackets, after removing thousands commas)
    p_nc = _strip_thousands_commas(p_raw)
    g_nc = _strip_thousands_commas(g_raw)
    if "," in p_nc and "," in g_nc and not (p_nc[0] in "([{" or g_nc[0] in "([{"):
        p_parts = _split_top_level(p_nc, ",")
        g_parts = _split_top_level(g_nc, ",")
        if len(p_parts) == len(g_parts) and len(p_parts) >= 2:
            used = [False] * len(g_parts)
            for pp in p_parts:
                found = False
                for j, gp in enumerate(g_parts):
                    if not used[j] and math_is_correct(pp, gp, _depth + 1):
                        used[j] = True
                        found = True
                        break
                if not found:
                    return False
            return True

    # Inequalities & equations
    if re.search(r"[=<>]|\\le|\\ge|\\ne", p_raw) and re.search(r"[=<>]|\\le|\\ge|\\ne", g_raw):
        rel = _compare_relation(p_raw, g_raw)
        if rel is not None:
            return rel

    # SymPy algebraic / numerical equivalence (try with i=I, and fallback i=symbol)
    for imag_i in (True, False):
        e1 = _to_sympy(p_raw, imag_i=imag_i)
        e2 = _to_sympy(g_raw, imag_i=imag_i)
        if e1 is not None and e2 is not None:
            if _sympy_equal(e1, e2):
                return True
            # Handle percent mismatch (e.g. pred "50%" vs gold "0.5" or pred "0.5" vs gold "50%")
            p_pct = "%" in p_raw
            g_pct = "%" in g_raw
            if p_pct != g_pct:
                if p_pct and _sympy_equal(e1 / 100, e2):
                    return True
                if g_pct and _sympy_equal(e1, e2 / 100):
                    return True
    return False


def math_outcome_reward(text: str, gold: str) -> dict:
    """Same reward structure as TriviaQA: 1.0 correct+format, 0.2 format only, 0.0 format error."""
    think, answer, fmt = split_response(text)
    correct = fmt and math_is_correct(answer, gold)
    reward = 1.0 if correct else (0.2 if fmt else 0.0)
    return {
        "thinking": think,
        "answer": answer,
        "format_ok": fmt,
        "correct": correct,
        "reward": reward,
    }


def math_gold_variants(gold: str, max_variants: int = 6) -> List[str]:
    """Build surface-form variants of a math gold answer for exact-complement scoring.

    Callers append `</answer>` to each variant before tokenizing, which makes every
    distinct variant strictly prefix-free in token space and prevents single-digit
    prefix collisions (e.g. '4' matching '42').
    """
    raw = gold.strip()
    cands = []

    def add(s: str):
        s = s.strip()
        if s and s not in cands:
            cands.append(s)

    add(raw)
    # Clean \dfrac/\tfrac -> \frac and drop \left/\right
    clean = re.sub(r"\\(?:d|t|c)?frac", r"\\frac", raw)
    clean = re.sub(r"\\(?:left|right)", "", clean)
    clean = re.sub(r"\s+", " ", clean).strip()
    add(clean)
    # Compact spacing (e.g. "(3, \frac{\pi}{2})" vs "( 3, \frac{\pi}{2} )")
    compact = re.sub(r"\(\s+", "(", clean)
    compact = re.sub(r"\s+\)", ")", compact)
    compact = re.sub(r"\s*,\s*", ", ", compact)
    add(compact)
    # Plain fraction form for simple \frac{a}{b} -> a/b and -a/b
    m_f = re.fullmatch(r"(-?)\s*\\frac\s*\{(-?\d+)\}\s*\{(\d+)\}", clean)
    if m_f:
        sign = m_f.group(1)
        num, den = m_f.group(2), m_f.group(3)
        if sign == "-" and num.startswith("-"):
            add(f"{num[1:]}/{den}")
        else:
            add(f"{sign}{num}/{den}")
            if sign == "":
                add(f"\\frac{{{num}}}{{{den}}}")
    # Strip \text{...} wrapper for word answers
    m_t = re.fullmatch(r"\\text\s*\{([^{}]+)\}", clean)
    if m_t:
        add(m_t.group(1).strip())
    # Strip ^\circ if degree answer
    if "\\circ" in clean:
        add(re.sub(r"\^\s*\{?\\circ\}?", "", clean).strip())
    # Also include dollar-wrapped / boxed fallback if room remains
    add(f"${clean}$")
    add(f"\\boxed{{{clean}}}")
    return cands[:max_variants]


def _parse_level(val) -> int:
    if isinstance(val, int):
        return val
    m = re.search(r"(\d+)", str(val))
    return int(m.group(1)) if m else 0


def _norm_problem_text(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip()).lower()


def make_math_split(cache_dir: str, out_dir: str, seed: int = 0) -> dict:
    """Build fixed MATH train (MATH-lighteval) and test (MATH-500) JSONL splits
    with strict zero-leakage assertion."""
    from datasets import load_dataset

    os.environ["HF_HOME"] = str(Path(cache_dir).resolve())
    tr = load_dataset("DigitalLearningGmbH/MATH-lighteval", "default", split="train", cache_dir=cache_dir)
    te = load_dataset("HuggingFaceH4/MATH-500", split="test", cache_dir=cache_dir)

    test_rows = []
    test_norm_set = set()
    for i, x in enumerate(te):
        prob = x["problem"].strip()
        ans = x["answer"].strip()
        assert ans, f"Empty gold answer in MATH-500 idx={i}"
        test_norm_set.add(_norm_problem_text(prob))
        test_rows.append({
            "qid": x.get("unique_id") or f"math500_{i:04d}",
            "question": prob,
            "value": ans,
            "aliases": math_gold_variants(ans),
            "level": _parse_level(x["level"]),
            "subject": x["subject"],
            "solution": x["solution"],
        })

    train_rows = []
    dropped_empty = 0
    dropped_overlap = 0
    for i, x in enumerate(tr):
        prob = x["problem"].strip()
        ans = extract_last_boxed(x["solution"])
        if not ans:
            dropped_empty += 1
            continue
        if _norm_problem_text(prob) in test_norm_set:
            dropped_overlap += 1
            continue
        train_rows.append({
            "qid": f"math_train_{i:05d}",
            "question": prob,
            "value": ans,
            "aliases": math_gold_variants(ans),
            "level": _parse_level(x["level"]),
            "subject": x["type"],
            "solution": x["solution"],
        })

    # Strict zero-leakage assertion on final saved sets
    tr_norms = {_norm_problem_text(r["question"]) for r in train_rows}
    te_norms = {_norm_problem_text(r["question"]) for r in test_rows}
    overlap = tr_norms & te_norms
    assert len(overlap) == 0, f"DATA LEAKAGE DETECTED: {len(overlap)} overlapping problems!"

    random.Random(seed).shuffle(train_rows)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "math_train.jsonl", "w") as f:
        for r in train_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(out / "math_test500.jsonl", "w") as f:
        for r in test_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    manifest = {
        "train_source": "DigitalLearningGmbH/MATH-lighteval (train)",
        "test_source": "HuggingFaceH4/MATH-500 (test)",
        "seed": seed,
        "n_train_raw": len(tr),
        "dropped_empty_boxed": dropped_empty,
        "dropped_overlap": dropped_overlap,
        "n_train": len(train_rows),
        "n_test": len(test_rows),
        "normalized_overlap_after_split": len(overlap),
        "train_level_counts": dict(sorted(Counter(r["level"] for r in train_rows).items())),
        "test_level_counts": dict(sorted(Counter(r["level"] for r in test_rows).items())),
    }
    (out / "split_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    return manifest


if __name__ == "__main__":
    import sys
    cdir = sys.argv[1] if len(sys.argv) > 1 else ".cache/hf"
    odir = sys.argv[2] if len(sys.argv) > 2 else "data/math"
    print(json.dumps(make_math_split(cdir, odir), indent=2, ensure_ascii=False))
