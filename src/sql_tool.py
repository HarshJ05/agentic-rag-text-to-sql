"""
Text-to-SQL: turns a plain-English business question into a SQL query,
runs it on the sales database, and writes an answer from the result.

Flow:
  question -> LLM writes SQL -> safety check -> run on SQLite
           -> if it fails, send the error back to the LLM to fix it (max 2 retries)
           -> LLM writes a short answer using ONLY the result table
"""

import re
import sqlite3

import pandas as pd
from langchain_core.prompts import ChatPromptTemplate

from src.llm import to_text
from src import config

# ---------------------------------------------------------------------------
# Schema: the LLM needs to know which tables and columns exist
# ---------------------------------------------------------------------------
SCHEMA_NOTES = """
Notes about the data:
- Revenue = SUM(order_items.line_revenue). Only count orders with status = 'Delivered' for revenue unless asked otherwise.
- Units sold = SUM(order_items.quantity).
- Dates are text in YYYY-MM-DD format. Use strftime('%Y-%m', order_date) for month.
- Data covers 2025-10-01 to 2026-09-30.
- channel values: 'Website', 'App', 'Marketplace', 'Quick Commerce', 'Offline Retail'.
- region values: 'North', 'South', 'East', 'West'.
- category values: 'Face Wash', 'Sunscreen', 'Hair Oil', 'Shampoo', 'Serum', 'Moisturiser', 'Baby Care', "Men's Grooming".
- An inventory row is low stock when stock_units < reorder_level.
- Average order value (AOV) = revenue / number of distinct orders.
"""


def get_connection():
    return sqlite3.connect(config.DB_PATH)


def get_schema_text() -> str:
    """Reads the CREATE TABLE statements + 2 example rows per table."""
    conn = get_connection()
    parts = []
    for (name, create_sql) in conn.execute(
        "SELECT name, sql FROM sqlite_master WHERE type='table' ORDER BY name"
    ):
        parts.append(create_sql.strip() + ";")
        sample = pd.read_sql_query(f"SELECT * FROM {name} LIMIT 2", conn)
        parts.append(f"-- example rows from {name}:\n-- " + sample.to_csv(index=False).replace("\n", "\n-- "))
    conn.close()
    return "\n".join(parts) + "\n" + SCHEMA_NOTES


# ---------------------------------------------------------------------------
# Safety: the app must only READ data, never change or delete it
# ---------------------------------------------------------------------------
FORBIDDEN = re.compile(r"\b(insert|update|delete|drop|alter|create|replace|attach|pragma|vacuum)\b", re.I)


def clean_sql(text: str) -> str:
    """LLMs often wrap SQL in ```sql ... ``` - remove that."""
    text = text.strip()
    text = re.sub(r"^```(?:sql)?", "", text, flags=re.I).strip()
    text = re.sub(r"```$", "", text).strip()
    return text.rstrip(";").strip()


def is_safe_sql(sql: str) -> tuple[bool, str]:
    if not re.match(r"^\s*(select|with)\b", sql, re.I):
        return False, "Query must start with SELECT or WITH."
    if FORBIDDEN.search(sql):
        return False, "Query contains a keyword that could change the data."
    if ";" in sql:
        return False, "Only one statement is allowed."
    return True, ""


def run_sql(sql: str) -> pd.DataFrame:
    conn = get_connection()
    try:
        return pd.read_sql_query(sql, conn)
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------
SQL_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a senior data analyst. Write ONE SQLite query that answers the question.\n"
            "Rules:\n"
            "- Use only the tables and columns in the schema.\n"
            "- Return only the SQL, no explanation, no markdown.\n"
            "- Give columns readable names with AS (e.g. AS revenue).\n"
            "- Round money to 0 decimals and percentages to 1 decimal.\n"
            "- If the question asks for a trend, group by month and order by month.\n"
            "- Add LIMIT 50 unless the question needs every row.\n"
            "- Wrap SUM/AVG results in COALESCE(..., 0) so 'nothing sold' returns 0, not NULL.\n\n"
            "Schema:\n{schema}",
        ),
        ("human", "Question: {question}\n{fix_note}"),
    ]
)

ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a business analyst explaining results to a brand manager.\n"
            "Answer in 2-4 short sentences using ONLY numbers that appear in the result table. "
            "Do not invent numbers. If the table is empty, say no matching data was found. "
            "Use Rs for money and Indian number style where easy (e.g. Rs 2.3 lakh).",
        ),
        ("human", "Question: {question}\n\nSQL used:\n{sql}\n\nResult table (CSV):\n{table}"),
    ]
)


def generate_sql(question: str, llm, fix_note: str = "") -> str:
    chain = SQL_PROMPT | llm | to_text
    return clean_sql(chain.invoke({"schema": get_schema_text(), "question": question, "fix_note": fix_note}))


def answer_question(question: str, llm) -> dict:
    """
    Returns a dict with: ok, sql, df, answer, attempts (list of what was tried).
    """
    attempts = []
    fix_note = ""
    for attempt in range(config.MAX_SQL_RETRIES + 1):
        sql = generate_sql(question, llm, fix_note)
        safe, reason = is_safe_sql(sql)
        if not safe:
            attempts.append({"sql": sql, "error": reason})
            fix_note = f"Your previous query was rejected: {reason} Write a read-only SELECT query."
            continue
        try:
            df = run_sql(sql)
        except Exception as e:  # SQL error -> give the error back to the LLM to fix (self-correction)
            attempts.append({"sql": sql, "error": str(e)})
            fix_note = f"Your previous query:\n{sql}\nfailed with error: {e}\nFix it."
            continue

        attempts.append({"sql": sql, "error": None})
        table = df.head(config.MAX_ROWS_FOR_LLM).to_csv(index=False)
        answer = (ANSWER_PROMPT | llm | to_text).invoke(
            {"question": question, "sql": sql, "table": table}
        )
        return {"ok": True, "sql": sql, "df": df, "answer": answer, "attempts": attempts}

    # Fallback: every attempt failed -> be honest instead of guessing
    return {
        "ok": False,
        "sql": attempts[-1]["sql"] if attempts else "",
        "df": pd.DataFrame(),
        "answer": "I couldn't build a working query for this question. Try rephrasing it "
        "(for example, name the product, month or region).",
        "attempts": attempts,
    }
