"""Deterministic SymPy symbolic equivalence grader for MATH-500 (`HuggingFaceH4/MATH-500`).

Implements balanced-brace `\\boxed{...}` extraction, canonical LaTeX normalization,
structured comparison for intervals/tuples/matrices/unordered solution sets, and
bounded SymPy symbolic + numeric equivalence without external `antlr4` dependencies.
"""

from __future__ import annotations

import math
import re
from typing import Any

import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

_SYMPY_TRANSFORMS = standard_transformations + (
    implicit_multiplication_application,
    convert_xor,
)

_SYMPY_LOCALS: dict[str, Any] = {
    "pi": sp.pi,
    "oo": sp.oo,
    "inf": sp.oo,
    "infty": sp.oo,
    "i": sp.I,
    "I": sp.I,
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
    "log": sp.log,
    "ln": sp.log,
    "exp": sp.exp,
    "abs": sp.Abs,
    "Abs": sp.Abs,
    "factorial": sp.factorial,
    "binomial": sp.binomial,
}

_UNIT_WORDS = (
    "degrees",
    "degree",
    "deg",
    "radians",
    "radian",
    "rad",
    "units",
    "unit",
    "square units",
    "cubic units",
    "dollars",
    "dollar",
    "cents",
    "cent",
    "percent",
    "cm",
    "mm",
    "km",
    "meters",
    "meter",
    "feet",
    "foot",
    "ft",
    "inches",
    "inch",
    "in",
    "miles",
    "mile",
    "hours",
    "hour",
    "minutes",
    "minute",
    "seconds",
    "second",
    "days",
    "day",
    "years",
    "year",
    "ways",
    "way",
    "people",
    "students",
    "apples",
    "items",
    "points",
)


def extract_boxed_answer(text: str) -> str | None:
    """Extract the last balanced `\\boxed{...}` (or `\\fbox{...}`) span from visible post-`</think>` output.

    Enforces strict visible-answer-only grading across all engines: strips closed `<think>...</think>`
    blocks, strips any unclosed `<think>...` scratchpad tail, and if a stray `</think>` closing tag
    is present takes only the visible suffix after the final `</think>`, with zero fallback into
    scratchpad reasoning text.
    """
    if not text:
        return None
    visible = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    if "<think>" in visible:
        visible = re.sub(r"<think>.*$", "", visible, flags=re.DOTALL)
    if "</think>" in visible:
        visible = visible.rsplit("</think>", 1)[1]
    visible = visible.strip()
    if not visible:
        return None

    for candidate_text in (visible,):
        spans: list[str] = []
        for macro in ("\\boxed", "\\fbox"):
            idx = 0
            while True:
                pos = candidate_text.find(macro, idx)
                if pos == -1:
                    break
                cur = pos + len(macro)
                while cur < len(candidate_text) and candidate_text[cur].isspace():
                    cur += 1
                if cur < len(candidate_text) and candidate_text[cur] == "{":
                    depth = 0
                    start = cur + 1
                    end = -1
                    for j in range(cur, len(candidate_text)):
                        ch = candidate_text[j]
                        if ch == "{":
                            depth += 1
                        elif ch == "}":
                            depth -= 1
                            if depth == 0:
                                end = j
                                break
                    if end != -1:
                        spans.append(candidate_text[start:end].strip())
                        idx = end + 1
                        continue
                else:
                    # Handle unbraced single-token \boxed 5
                    m_tok = re.match(r"([^\s$,;]+)", candidate_text[cur:])
                    if m_tok:
                        spans.append(m_tok.group(1).strip())
                        idx = cur + len(m_tok.group(1))
                        continue
                idx = pos + len(macro)
        if spans:
            return spans[-1]

    # Secondary fallbacks if model omitted \boxed{}
    m_hash = re.findall(r"####\s*([^\n]+)", visible)
    if m_hash:
        return m_hash[-1].strip()
    m_final = re.findall(
        r"(?:final answer|the answer is|therefore,?\s+the answer is)\s*(?:is\s*)?[:=]?\s*\$?([^\n.$]+?)\$?(?:\.|\s|$)",
        visible,
        flags=re.IGNORECASE,
    )
    if m_final:
        return m_final[-1].strip()
    return None


def _read_braced_or_atom(s: str, pos: int) -> tuple[str, int] | None:
    n = len(s)
    while pos < n and s[pos].isspace():
        pos += 1
    if pos >= n:
        return None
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
        return None
    if s[pos] == "\\":
        m = re.match(r"\\[A-Za-z]+", s[pos:])
        if m:
            return m.group(0), pos + len(m.group(0))
    return s[pos], pos + 1


def _replace_frac_macros(s: str) -> str:
    """Recursively expand `\\frac`, `\\dfrac`, `\\tfrac`, `\\cfrac` into `((num)/(den))`."""
    out: list[str] = []
    i = 0
    n = len(s)
    macros = ("\\dfrac", "\\tfrac", "\\cfrac", "\\frac")
    while i < n:
        matched: str | None = None
        for mc in macros:
            if s.startswith(mc, i) and (i + len(mc) == n or not s[i + len(mc)].isalpha()):
                matched = mc
                break
        if matched is not None:
            r1 = _read_braced_or_atom(s, i + len(matched))
            if r1 is not None:
                num, p1 = r1
                r2 = _read_braced_or_atom(s, p1)
                if r2 is not None:
                    den, p2 = r2
                    num_e = _replace_frac_macros(num)
                    den_e = _replace_frac_macros(den)
                    out.append(f"(({num_e})/({den_e}))")
                    i = p2
                    continue
        out.append(s[i])
        i += 1
    return "".join(out)


def _replace_sqrt_macros(s: str) -> str:
    """Recursively expand `\\sqrt[k]{x}` and `\\sqrt{x}` into SymPy syntax."""
    out: list[str] = []
    i = 0
    n = len(s)
    while i < n:
        if s.startswith("\\sqrt", i) and (i + 5 == n or not s[i + 5].isalpha()):
            cur = i + 5
            while cur < n and s[cur].isspace():
                cur += 1
            root_idx: str | None = None
            if cur < n and s[cur] == "[":
                end_br = s.find("]", cur + 1)
                if end_br != -1:
                    root_idx = _replace_sqrt_macros(s[cur + 1 : end_br])
                    cur = end_br + 1
            r = _read_braced_or_atom(s, cur)
            if r is not None:
                body, p_end = r
                body_e = _replace_sqrt_macros(body)
                if root_idx is not None:
                    out.append(f"(({body_e})**(1/({root_idx})))")
                else:
                    out.append(f"sqrt({body_e})")
                i = p_end
                continue
        out.append(s[i])
        i += 1
    return "".join(out)


def _replace_binom_macros(s: str) -> str:
    """Expand `\\binom{n}{k}` / `\\dbinom` / `\\tbinom` into `binomial(n, k)`."""
    out: list[str] = []
    i = 0
    n = len(s)
    macros = ("\\dbinom", "\\tbinom", "\\binom")
    while i < n:
        matched: str | None = None
        for mc in macros:
            if s.startswith(mc, i) and (i + len(mc) == n or not s[i + len(mc)].isalpha()):
                matched = mc
                break
        if matched is not None:
            r1 = _read_braced_or_atom(s, i + len(matched))
            if r1 is not None:
                a, p1 = r1
                r2 = _read_braced_or_atom(s, p1)
                if r2 is not None:
                    b, p2 = r2
                    out.append(f"binomial({_replace_binom_macros(a)},{_replace_binom_macros(b)})")
                    i = p2
                    continue
        out.append(s[i])
        i += 1
    return "".join(out)


def _strip_latex_wrappers(s: str) -> str:
    s = s.strip()
    # Strip enclosing $ or \( ... \)
    if s.startswith("$$") and s.endswith("$$") and len(s) >= 4:
        s = s[2:-2].strip()
    elif s.startswith("$") and s.endswith("$") and len(s) >= 2:
        s = s[1:-1].strip()
    if s.startswith("\\(") and s.endswith("\\)"):
        s = s[2:-2].strip()
    if s.startswith("\\[") and s.endswith("\\]"):
        s = s[2:-2].strip()

    # Remove display/sizing/spacing macros
    s = re.sub(r"\\(?:left|right|big|Big|bigg|Bigg|displaystyle|textstyle|scriptstyle)\b", "", s)
    s = re.sub(r"\\(?:,|;|!|:|quad|qquad| )", " ", s)
    s = s.replace("\\$", "").replace("$", "")
    s = s.replace("\\%", "%")
    s = re.sub(r"\^\s*\{\s*\\circ\s*\}", "", s)
    s = re.sub(r"\^\s*\\circ", "", s)
    s = s.replace("\\circ", "").replace("°", "")

    # Unwrap \text{...}, \mathrm{...}, \mathbf{...}, \textbf{...}, \operatorname{...}, \mbox{...}
    for _ in range(3):
        prev = s
        s = re.sub(
            r"\\(?:text|textrm|textbf|mathrm|mathbf|mathit|mbox|operatorname)\s*\{([^{}]*)\}",
            r" \1 ",
            s,
        )
        if s == prev:
            break

    # Remove trailing unit words (e.g., "270/7 degrees", "42 cm")
    s = s.strip()
    for uw in _UNIT_WORDS:
        s = re.sub(rf"(?:\s+|(?<=\d)|(?<=\}})){re.escape(uw)}\.?$", "", s, flags=re.IGNORECASE).strip()

    # Remove trailing period
    if s.endswith(".") and not re.search(r"\d\.$", s):
        s = s[:-1].strip()

    # Replace Unicode minus / multiplication / pi / infinity
    s = s.replace("−", "-").replace("–", "-").replace("×", "*").replace("·", "*")
    s = s.replace("π", "\\pi").replace("∞", "\\infty")

    # Normalize thousands separators like 1,234 -> 1234 (only when NOT a list of numbers)
    s = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", s)
    # Normalize mixed numbers like `3\frac{1}{2}` -> `(3 + \frac{1}{2})`
    s = re.sub(r"(?<!\w)(\d+)\s*\\(?:d|t|c)?frac\s*\{", r"(\1 + \\frac{", s)
    # Close paren added above: simpler safe rewrite for explicit mixed fractions `\d+\s*\frac{a}{b}`
    # Revert if regex introduced unbalanced parens
    if s.count("(") != s.count(")"):
        s = re.sub(r"\((\d+) \+ \\frac\{", r"\1 + \\frac{", s)

    return re.sub(r"\s+", " ", s).strip()


def _latex_to_sympy_expr(raw: str) -> sp.Expr | None:
    """Convert normalized LaTeX string to a SymPy expression (bounded, safe)."""
    s = _strip_latex_wrappers(raw)
    if not s or len(s) > 220:
        return None
    # Strip trailing `%` only if purely numeric percentage (handled outside if both have %)
    if s.endswith("%"):
        s = s[:-1].strip()
    # Expand LaTeX macros
    s = _replace_frac_macros(s)
    s = _replace_sqrt_macros(s)
    s = _replace_binom_macros(s)

    # Replace common LaTeX operators & symbols
    replacements = (
        ("\\cdot", "*"),
        ("\\times", "*"),
        ("\\div", "/"),
        ("\\pi", "pi"),
        ("\\infty", "oo"),
        ("\\sin", "sin"),
        ("\\cos", "cos"),
        ("\\tan", "tan"),
        ("\\cot", "cot"),
        ("\\sec", "sec"),
        ("\\csc", "csc"),
        ("\\arcsin", "asin"),
        ("\\arccos", "acos"),
        ("\\arctan", "atan"),
        ("\\ln", "ln"),
        ("\\log", "log"),
        ("\\exp", "exp"),
        ("\\lvert", "Abs("),
        ("\\rvert", ")"),
        ("\\|", ""),
        ("\\{", "("),
        ("\\}", ")"),
        ("{", "("),
        ("}", ")"),
    )
    for src, dst in replacements:
        s = s.replace(src, dst)

    # Convert log_b(x) -> (log(x)/log(b))
    s = re.sub(r"log_\(?([^()\s]+)\)?\s*\(([^()]+)\)", r"(log(\2)/log(\1))", s)
    # Convert |x| -> Abs(x)
    s = re.sub(r"\|([^|]+)\|", r"Abs(\1)", s)
    # Convert simple factorials `5!` -> `factorial(5)`
    s = re.sub(r"(\d+)\s*!", r"factorial(\1)", s)
    # Reject leftover raw backslashes or invalid chars
    if "\\" in s or any(c in s for c in ("=", "<", ">", ";", "[", "]", "\n")):
        return None

    try:
        expr = parse_expr(s, local_dict=_SYMPY_LOCALS, transformations=_SYMPY_TRANSFORMS, evaluate=True)
        if isinstance(expr, sp.Basic) and not isinstance(expr, (sp.Tuple, tuple)):
            return expr  # type: ignore[return-value]
    except Exception:
        return None
    return None


def _sympy_equiv(a: str, b: str) -> bool:
    ea = _latex_to_sympy_expr(a)
    eb = _latex_to_sympy_expr(b)
    if ea is None or eb is None:
        return False
    try:
        if ea == eb:
            return True
        diff = ea - eb
        if diff == 0:
            return True
        if sp.simplify(diff) == 0:
            return True
    except Exception:
        pass
    # Numeric check for constant expressions
    try:
        if not ea.free_symbols and not eb.free_symbols:
            va = complex(ea.evalf(30))
            vb = complex(eb.evalf(30))
            if math.isfinite(va.real) and math.isfinite(va.imag) and math.isfinite(vb.real) and math.isfinite(vb.imag):
                scale = max(1.0, abs(va), abs(vb))
                if abs(va - vb) <= 1e-7 * scale:
                    return True
    except Exception:
        pass
    return False


def _split_top_level(s: str, sep: str = ",") -> list[str]:
    parts: list[str] = []
    depth_p = 0
    depth_b = 0
    depth_c = 0
    cur: list[str] = []
    for ch in s:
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
        if ch == sep and depth_p == 0 and depth_b == 0 and depth_c == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    parts.append("".join(cur).strip())
    return parts


def _parse_matrix(s: str) -> list[list[str]] | None:
    m = re.match(r"^\\begin\{[pbvBV]?matrix\}(.*)\\end\{[pbvBV]?matrix\}$", s.strip(), flags=re.DOTALL)
    if not m:
        return None
    body = m.group(1).strip()
    rows = [r.strip() for r in re.split(r"\\\\", body) if r.strip()]
    return [[c.strip() for c in r.split("&")] for r in rows]


def _expand_pm(s: str) -> list[str] | None:
    if "\\pm" not in s and "±" not in s:
        return None
    norm = s.replace("±", "\\pm")
    parts = norm.split("\\pm")
    if len(parts) != 2:
        return None
    lhs, rhs = parts[0].strip(), parts[1].strip()
    return [f"({lhs})+({rhs})", f"({lhs})-({rhs})"]


def _canon_text(s: str) -> str:
    return re.sub(r"\s+", "", _strip_latex_wrappers(s)).lower()


def is_math500_equivalent(pred_raw: str | None, gold_raw: str) -> bool:
    """Return True iff `pred_raw` is mathematically or canonically equivalent to `gold_raw`."""
    if pred_raw is None:
        return False
    p = _strip_latex_wrappers(pred_raw)
    g = _strip_latex_wrappers(gold_raw)
    if not p or not g:
        return False

    # Strip leading variable assignment like `x = 5` if gold has no `=`
    if "=" in p and "=" not in g:
        lhs, rhs = p.rsplit("=", 1)
        if len(lhs.strip()) <= 8:
            p = rhs.strip()
    if "=" in g and "=" not in p:
        lhs, rhs = g.rsplit("=", 1)
        if len(lhs.strip()) <= 8:
            g = rhs.strip()

    # 1. Exact canonical string match (covers text answers like "Evelyn", "east", "even")
    if _canon_text(p) == _canon_text(g):
        return True

    # 2. Matrix equality
    mp = _parse_matrix(p)
    mg = _parse_matrix(g)
    if mp is not None and mg is not None:
        if len(mp) != len(mg):
            return False
        return all(
            len(rp) == len(rg) and all(is_math500_equivalent(cp, cg) for cp, cg in zip(rp, rg, strict=True))
            for rp, rg in zip(mp, mg, strict=True)
        )

    # 3. Union of intervals (`\cup`)
    if "\\cup" in p or "\\cup" in g:
        up = [x.strip() for x in p.split("\\cup")]
        ug = [x.strip() for x in g.split("\\cup")]
        if len(up) == len(ug) and len(up) > 1:
            return all(is_math500_equivalent(a, b) for a, b in zip(up, ug, strict=True))

    # 4. Intervals or ordered tuples: `(a, b)`, `[a, b]`, `(a, b]`, `[a, b)`, `(x, y, z)`
    if len(p) >= 3 and len(g) >= 3 and p[0] in "([" and p[-1] in ")]" and g[0] in "([" and g[-1] in ")]":
        if p[0] == g[0] and p[-1] == g[-1]:
            ep = _split_top_level(p[1:-1], ",")
            eg = _split_top_level(g[1:-1], ",")
            if len(ep) == len(eg) and len(ep) >= 2:
                return all(is_math500_equivalent(a, b) for a, b in zip(ep, eg, strict=True))

    # 5. `a \pm b` expanded to 2-element unordered set vs comma list or `\pm`
    pm_p = _expand_pm(p)
    pm_g = _expand_pm(g)
    if pm_p is not None or pm_g is not None:
        sp_list = pm_p if pm_p is not None else _split_top_level(p, ",")
        sg_list = pm_g if pm_g is not None else _split_top_level(g, ",")
        if len(sp_list) == len(sg_list) == 2:
            return (
                (is_math500_equivalent(sp_list[0], sg_list[0]) and is_math500_equivalent(sp_list[1], sg_list[1]))
                or (is_math500_equivalent(sp_list[0], sg_list[1]) and is_math500_equivalent(sp_list[1], sg_list[0]))
            )

    # 6. Top-level comma-separated unordered solution lists (e.g. `1, -2` vs `-2, 1`)
    lp = _split_top_level(p, ",")
    lg = _split_top_level(g, ",")
    if len(lp) > 1 and len(lp) == len(lg):
        used = [False] * len(lg)
        for item_p in lp:
            found = False
            for j, item_g in enumerate(lg):
                if not used[j] and is_math500_equivalent(item_p, item_g):
                    used[j] = True
                    found = True
                    break
            if not found:
                return False
        return True

    # 7. Single-expression SymPy symbolic / numeric equivalence
    if _sympy_equiv(p, g):
        return True

    # Handle explicit percentage equivalence (e.g. `25%` vs `25` or `0.25`)
    if p.endswith("%") != g.endswith("%"):
        p_no = p[:-1].strip() if p.endswith("%") else p
        g_no = g[:-1].strip() if g.endswith("%") else g
        if _sympy_equiv(p_no, g_no):
            return True
        if p.endswith("%") and _sympy_equiv(f"({p_no})/100", g_no):
            return True
        if g.endswith("%") and _sympy_equiv(p_no, f"({g_no})/100"):
            return True

    return False


def grade_math500_response(response_text: str, gold_answer: str) -> dict[str, Any]:
    """Extract and symbolically grade one MATH-500 model response."""
    pred = extract_boxed_answer(response_text)
    ok = is_math500_equivalent(pred, gold_answer)
    return {
        "pred": pred,
        "gold": gold_answer,
        "ok": bool(ok),
    }
