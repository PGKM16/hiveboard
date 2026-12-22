"""Answer extraction and grading for MATH problems."""

from __future__ import annotations

import re
from functools import lru_cache


def extract_answer(text):
    """Content of the last \\boxed{...}, braces matched; None if there is none."""
    start = text.rfind("\\boxed{")
    if start < 0:
        return None
    i, depth = start + len("\\boxed{"), 1
    for j in range(i, len(text)):
        depth += {"{": 1, "}": -1}.get(text[j], 0)
        if depth == 0:
            return normalize(text[i:j]) or None
    return None


def normalize(s):
    """Light canonical form so trivially different spellings become the same key."""
    s = s.strip().strip("$").strip()
    s = re.sub(r"\\text\{\s*([^{}]*)\}", r"\1", s)
    for a, b in [
        ("\\left", ""), ("\\right", ""), ("\\!", ""), ("\\,", ""), ("\\;", ""), ("\\ ", ""),
        ("\\dfrac", "\\frac"), ("\\tfrac", "\\frac"), ("^{\\circ}", ""), ("^\\circ", ""),
        ("\\%", ""), ("%", ""), ("\\$", ""),
    ]:
        s = s.replace(a, b)
    s = s.replace(" ", "").rstrip(".")
    s = re.sub(r"√(?:\((\w+)\)|(\d+|[a-z]))", lambda m: "\\sqrt{%s}" % (m[1] or m[2]), s)
    s = re.sub(r"\\sqrt(\d)(?!\d)", r"\\sqrt{\1}", s)
    if re.fullmatch(r"-?\d{1,3}(,\d{3})+", s):
        s = s.replace(",", "")
    if re.fullmatch(r"-?\d+\.0+", s):
        s = s.split(".")[0]
    return s


@lru_cache(maxsize=None)
def same(pred, gold):
    """Mathematical equivalence via math-verify, with string equality as a fast path."""
    if pred is None:
        return False
    if normalize(pred) == normalize(gold):
        return True
    try:
        from math_verify import parse, verify

        return bool(verify(parse(f"${gold}$"), parse(f"${pred}$")))
    except Exception:
        return False
