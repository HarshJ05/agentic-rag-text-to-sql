"""
The "agent": decides which tool should answer a question, then calls it.

Tools:
  - sql      -> numbers from the sales database (revenue, units, regions, stock)
  - reviews  -> what customers are saying (RAG over reviews)
  - both     -> e.g. "Why did sunscreen sales drop in the South?" needs numbers AND reviews

The router is an LLM call that returns JSON. If that fails, a simple keyword rule is the fallback.
"""

import json
import re

from langchain_core.prompts import ChatPromptTemplate

from src.llm import log, to_text
from src import answer_cache, evaluator, review_rag, sql_tool

CATEGORIES = ["Face Wash", "Sunscreen", "Hair Oil", "Shampoo", "Serum", "Moisturiser", "Baby Care", "Men's Grooming"]
REGIONS = ["North", "South", "East", "West"]

ROUTER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Decide which data source answers a question for a beauty & personal care brand.\n"
            '- "sql": sales numbers, revenue, orders, units, channels, regions, inventory/stock, trends.\n'
            '- "reviews": what customers say, complaints, feedback, sentiment, why people like/dislike something.\n'
            '- "both": questions that need numbers AND customer opinions (e.g. why sales or ratings changed).\n'
            "Also extract filters if mentioned.\n"
            f"category must be one of {CATEGORIES} or null. region must be one of {REGIONS} or null.\n"
            'Return ONLY JSON like {{"route": "sql", "category": null, "region": null, "reason": "..."}}',
        ),
        ("human", "{question}"),
    ]
)

REVIEW_WORDS = re.compile(r"review|complain|feedback|say|said|feel|like|dislike|unhappy|happy|sentiment|why|rating|issue", re.I)
SQL_WORDS = re.compile(r"revenue|sales|sold|orders?|units|stock|inventory|aov|channel|trend|month|top|how many|how much", re.I)


def keyword_route(question: str) -> dict:
    r, s = bool(REVIEW_WORDS.search(question)), bool(SQL_WORDS.search(question))
    route = "both" if (r and s) else ("reviews" if r else "sql")
    category = next((c for c in CATEGORIES if c.lower() in question.lower()), None)
    region = next((g for g in REGIONS if g.lower() in question.lower()), None)
    return {"route": route, "category": category, "region": region, "reason": "keyword fallback"}


def route(question: str, llm) -> dict:
    # Clear-cut questions (only sales words, or only review words) are routed by keywords:
    # no AI call needed, which saves several seconds. The AI router handles the ambiguous ones.
    r, s = bool(REVIEW_WORDS.search(question)), bool(SQL_WORDS.search(question))
    if r != s:
        decision = keyword_route(question)
        decision["reason"] = "keyword rule (clear-cut question)"
        return decision
    try:
        raw = (ROUTER_PROMPT | llm | to_text).invoke({"question": question})
        raw = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.I).strip()
        decision = json.loads(raw)
        if decision.get("route") not in ("sql", "reviews", "both"):
            raise ValueError("bad route")
        if decision.get("category") not in CATEGORIES:
            decision["category"] = None
        if decision.get("region") not in REGIONS:
            decision["region"] = None
        return decision
    except Exception as e:
        log(f"router failed, using keyword fallback: {type(e).__name__}: {str(e)[:500]}")
        if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e) or "API key" in str(e) or "403" in str(e):
            raise  # rate limit / key problems: tell the user instead of silently continuing
        return keyword_route(question)


COMBINE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Combine a sales-data finding and a customer-review finding into one answer for a brand manager. "
            "Keep the numbers and the [R0123] citations exactly as given. 3-6 sentences, then one line "
            "starting 'Suggested next step:'.",
        ),
        ("human", "Question: {question}\n\nSales data finding:\n{sql_answer}\n\nReview finding:\n{review_answer}"),
    ]
)


def ask(question: str, llm, index, on_step=None) -> dict:
    """
    on_step: optional function the UI passes in to show live progress, e.g. on_step("Writing SQL").
    """
    import time

    timings = {}
    started = time.time()

    def step(text):
        timings[text] = time.time()
        (on_step or (lambda t: None))(text)

    log(f"question: {question}")
    cached = answer_cache.get(question)
    if cached:
        log("answered from cache")
        return dict(cached, cached=True)

    step("Choosing the right data source")
    decision = route(question, llm)
    filters = {"category": decision.get("category"), "region": decision.get("region")}
    result = {"question": question, "route": decision, "sql": None, "reviews": None}

    if decision["route"] in ("sql", "both"):
        step("Writing and running SQL on the sales database")
        sql_res = sql_tool.answer_question(question, llm)
        sql_res["grounding"] = evaluator.check_numbers(sql_res["answer"], sql_res["df"])
        result["sql"] = sql_res

    if decision["route"] in ("reviews", "both"):
        step("Searching customer reviews and checking citations")
        result["reviews"] = review_rag.answer_question(question, llm, index, filters)

    if decision["route"] == "both":
        step("Combining sales numbers with what customers say")
        result["answer"] = (COMBINE_PROMPT | llm | to_text).invoke(
            {
                "question": question,
                "sql_answer": result["sql"]["answer"],
                "review_answer": result["reviews"]["answer"],
            }
        )
    elif decision["route"] == "sql":
        result["answer"] = result["sql"]["answer"]
    else:
        result["answer"] = result["reviews"]["answer"]

    # log how long each step took, to find what is slow
    marks = list(timings.items()) + [("end", time.time())]
    parts = [f"{name[:25]}={marks[i + 1][1] - t:.1f}s" for i, (name, t) in enumerate(marks[:-1])]
    log(f"done in {time.time() - started:.1f}s | " + " | ".join(parts))
    answer_cache.put(question, result)
    return result
