"""
Checks that reduce hallucination.

1. check_citations(): for review answers - every [R0123] cited must be a review we
   actually retrieved, and the answer must cite at least one review.
2. check_numbers(): for SQL answers - every number in the written answer should
   appear in the SQL result table (so the LLM didn't invent a figure).
"""

import re

import pandas as pd

CITATION = re.compile(r"R\d{4}")


def check_citations(answer: str, retrieved_ids: set) -> dict:
    cited = set(CITATION.findall(answer))
    fake = sorted(cited - retrieved_ids)
    passed = bool(cited) and not fake
    return {"passed": passed, "cited": sorted(cited), "fake_citations": fake}


def _numbers_in_text(text: str) -> list[float]:
    nums = []
    for raw in re.findall(r"\d[\d,]*\.?\d*", text):
        try:
            nums.append(float(raw.replace(",", "")))
        except ValueError:
            pass
    return nums


def check_numbers(answer: str, df: pd.DataFrame) -> dict:
    """
    Simple grounding score. Lakh/crore conversions and rounding make exact matching hard,
    so a number counts as grounded if it is within 1% of any table value (or of value/1e5, value/1e7).
    Years, months and small counts like '3 products' are ignored.
    """
    if df is None or df.empty:
        return {"score": None, "ungrounded": []}

    table_values = []
    for col in df.columns:
        for v in pd.to_numeric(df[col], errors="coerce").dropna():
            table_values += [v, v / 1e3, v / 1e5, v / 1e7]  # raw, thousand, lakh, crore
        # also numbers inside text columns, e.g. months '2026-04' or '150ml' in a product name
        if not pd.api.types.is_numeric_dtype(df[col]):
            for s in df[col].astype(str):
                table_values += _numbers_in_text(s)

    checked, ungrounded = 0, []
    for n in _numbers_in_text(answer):
        if n.is_integer() and (n <= 12 or 2000 <= n <= 2030):  # skip small counts like "top 5", months, years
            continue
        checked += 1
        if not any(abs(n - v) <= max(0.01 * abs(v), 0.05) for v in table_values):
            ungrounded.append(n)

    score = None if checked == 0 else round(100 * (checked - len(ungrounded)) / checked)
    return {"score": score, "ungrounded": ungrounded}
