"""Unit tests for the deterministic SymPy MATH-500 symbolic grader (`math500_grader.py`)."""

from __future__ import annotations

import pytest

from lattice_llm.math500_grader import (
    extract_boxed_answer,
    grade_math500_response,
    is_math500_equivalent,
)


def test_extract_boxed_nested_braces_and_think_strip() -> None:
    text = (
        "<think>Draft guess \\boxed{999} wait no.</think>\n"
        "The polar coordinates are $\\boxed{\\left( 3, \\frac{\\pi}{2} \\right)}$."
    )
    assert extract_boxed_answer(text) == "\\left( 3, \\frac{\\pi}{2} \\right)"


def test_extract_boxed_matrix() -> None:
    text = "Thus $v = \\boxed{\\begin{pmatrix} -1/3 \\\\ 2/3 \\\\ 5/3 \\end{pmatrix}}$."
    assert extract_boxed_answer(text) == "\\begin{pmatrix} -1/3 \\\\ 2/3 \\\\ 5/3 \\end{pmatrix}"


@pytest.mark.parametrize(
    ("pred", "gold"),
    [
        ("\\frac{14}{3}", "14/3"),
        ("\\dfrac{14}{3}", "4.6666666667"),
        ("\\left( 3, \\frac{\\pi}{2} \\right)", "(3, pi/2)"),
        ("p - q", "-q + p"),
        ("(a+5)(b+2)", "ab + 2a + 5b + 10"),
        ("-2, 1", "1,-2"),
        ("1 + \\sqrt{19}, 1 - \\sqrt{19}", "1 \\pm \\sqrt{19}"),
        ("145", "145^\\circ"),
        ("\\frac{270}{7}", "\\frac{270}7\\text{ degrees}"),
        ("x = 42", "42"),
        ("\\text{Evelyn}", "Evelyn"),
        ("(3, 4]", "(3,4]"),
        ("(2, \\infty)", "(2,\\infty)"),
        ("\\begin{pmatrix} -\\frac{1}{3} \\\\ \\frac{2}{3} \\\\ \\frac{5}{3} \\end{pmatrix}", "\\begin{pmatrix} -1/3 \\\\ 2/3 \\\\ 5/3 \\end{pmatrix}"),
        ("1,234", "1234"),
        ("\\frac{1}{\\sqrt{2}}", "\\frac{\\sqrt{2}}{2}"),
        ("25\\%", "25"),
        ("\\binom{5}{2}", "10"),
        ("5!", "120"),
    ],
)
def test_math500_positive_equivalences(pred: str, gold: str) -> None:
    assert is_math500_equivalent(pred, gold), f"Expected equivalent: pred={pred!r}, gold={gold!r}"


@pytest.mark.parametrize(
    ("pred", "gold"),
    [
        ("14/5", "\\frac{14}{3}"),
        ("(3, 4)", "(3, 4]"),
        ("(\\frac{\\pi}{2}, 3)", "\\left( 3, \\frac{\\pi}{2} \\right)"),
        ("p + q", "p - q"),
        ("41", "42"),
        ("1, 2", "1, -2"),
        ("west", "\\text{east}"),
        (None, "42"),
        ("", "42"),
    ],
)
def test_math500_negative_non_equivalences(pred: str | None, gold: str) -> None:
    assert not is_math500_equivalent(pred, gold), f"Expected NOT equivalent: pred={pred!r}, gold={gold!r}"


def test_grade_math500_response_end_to_end() -> None:
    r = grade_math500_response(
        "Simplifying gives $\\frac{28}{6} = \\boxed{\\frac{14}{3}}$.",
        "\\frac{14}{3}",
    )
    assert r["ok"] is True
    assert r["pred"] == "\\frac{14}{3}"


def test_extract_boxed_unclosed_think_returns_none() -> None:
    # Truncated mid-thought scratchpad must NEVER receive credit (strict visible-answer-only)
    text = "<think>Let me guess \\boxed{42} and keep checking the boundary..."
    assert extract_boxed_answer(text) is None
    r = grade_math500_response(text, "42")
    assert r["ok"] is False
    assert r["pred"] is None


def test_extract_boxed_closed_think_without_visible_answer_returns_none() -> None:
    text = "<think>Maybe the answer is \\boxed{42}.</think>\n   "
    assert extract_boxed_answer(text) is None
    assert grade_math500_response(text, "42")["ok"] is False


def test_extract_boxed_stray_close_think_uses_visible_tail() -> None:
    text = "Scratchpad guess \\boxed{999}</think>\nThe final answer is $\\boxed{42}$."
    assert extract_boxed_answer(text) == "42"
    assert grade_math500_response(text, "42")["ok"] is True
