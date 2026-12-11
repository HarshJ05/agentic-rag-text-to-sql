"""
Evaluation: measures how accurate the system is on a fixed set of test questions.

SQL questions:   the LLM's query result is compared with a hand-written "golden" query.
Review questions: the answer must (a) pass the citation check and
                  (b) mention at least one expected keyword.

Run from the project folder:   python -m eval.run_eval
Then use the REAL numbers it prints when you talk about accuracy.
"""

import json
import time
from pathlib import Path

from src import review_rag, sql_tool
from src.llm import get_embeddings, get_llm


def _normalise(v):
    """Numbers become rounded floats/ints (numpy or not), everything else lower-case text."""
    try:
        return round(float(v))
    except (TypeError, ValueError):
        return str(v).strip().lower()


def first_value(df):
    if df is None or df.empty:
        return None
    return _normalise(df.iloc[0, 0])


def values_in(df):
    """All values of the first row, normalised, so extra columns in the LLM's answer don't fail the test."""
    if df is None or df.empty:
        return set()
    return {_normalise(v) for v in df.iloc[0].tolist()}


def main():
    tests = json.loads((Path(__file__).parent / "test_questions.json").read_text())
    llm = get_llm()
    index = review_rag.load_index(get_embeddings())

    print("=== SQL questions ===")
    sql_pass, retries_used = 0, 0
    for t in tests["sql"]:
        time.sleep(6)  # stay under the free-tier requests-per-minute limit
        expected = first_value(sql_tool.run_sql(t["golden_sql"]))
        res = sql_tool.answer_question(t["question"], llm)
        retries_used += len(res["attempts"]) - 1
        ok = res["ok"] and expected in values_in(res["df"])
        sql_pass += ok
        print(f"[{'PASS' if ok else 'FAIL'}] {t['question']}\n        expected={expected}  got={values_in(res['df'])}")
    print(f"SQL accuracy: {sql_pass}/{len(tests['sql'])}  (self-correction retries used: {retries_used})\n")

    print("=== Review questions ===")
    rv_pass = 0
    for t in tests["reviews"]:
        time.sleep(6)
        res = review_rag.answer_question(t["question"], llm, index, t["filters"])
        cited_ok = bool(res["check"] and res["check"]["passed"])
        kw_ok = any(k in res["answer"].lower() for k in t["expected_keywords"])
        ok = cited_ok and kw_ok
        rv_pass += ok
        print(f"[{'PASS' if ok else 'FAIL'}] {t['question']}  (citations ok={cited_ok}, keywords ok={kw_ok})")
    print(f"Review accuracy: {rv_pass}/{len(tests['reviews'])}")

    total = sql_pass + rv_pass
    n = len(tests["sql"]) + len(tests["reviews"])
    print(f"\nOVERALL: {total}/{n} = {100 * total / n:.0f}%")


if __name__ == "__main__":
    main()
