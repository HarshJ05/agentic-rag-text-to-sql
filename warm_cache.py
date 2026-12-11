"""
Pre-answers the demo questions so they come back instantly during a demo.
Run with warm_cache.bat. Questions that fail (e.g. Gemini overloaded) are skipped; run it again later.
"""

import time

from src.agent import ask
from src.llm import get_embeddings, get_llm
from src.review_rag import load_index

QUESTIONS = [
    "Which 5 products made the most revenue?",
    "Show monthly sunscreen revenue",
    "Which channel has the highest average order value?",
    "What are customers complaining about in sunscreen reviews from the South?",
    "Why are people unhappy with the niacinamide serum?",
    "Onion hair oil sales dropped in July in Delhi. Why?",
]

llm, index = get_llm(fast=True), load_index(get_embeddings())
for q in QUESTIONS:
    start = time.time()
    try:
        res = ask(q, llm, index)
        print(f"[OK]   {time.time() - start:5.1f}s  {q}" + ("  (already cached)" if res.get("cached") else ""))
    except Exception as e:
        print(f"[SKIP] {q}  ->  {type(e).__name__}: {str(e)[:120]}")
    time.sleep(5)  # stay under the free-tier requests-per-minute limit
print("Done. Cached answers are in data/answer_cache.pkl")
