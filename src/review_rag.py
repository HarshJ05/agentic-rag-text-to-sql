"""
RAG over customer reviews (Retrieval-Augmented Generation).

Why RAG? An LLM has never seen OUR reviews. So we:
  1. Turn every review into an embedding (a list of numbers that captures its meaning)
     and store them in a FAISS vector index.            -> build_index()
  2. For a question, find the most similar reviews.     -> retrieve()
  3. Give only those reviews to the LLM and ask it to answer
     and cite review IDs like [R0123].                   -> answer_question()
  4. Check the citations are real (hallucination check). -> evaluator.check_citations()

Also: extract_themes() groups all reviews of a category into complaint / praise themes.
"""

import json
import re

import pandas as pd
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate

from src.llm import to_text
from src import config, evaluator


def load_reviews() -> pd.DataFrame:
    return pd.read_csv(config.REVIEWS_PATH)


# ---------------------------------------------------------------------------
# 1. Build / load the vector index
# ---------------------------------------------------------------------------
def build_index(embeddings) -> FAISS:
    df = load_reviews()
    docs = [
        Document(
            # the text that gets embedded: product + review, so "sunscreen sticky" matches well
            page_content=f"{row.product_name} ({row.category}): {row.review_text}",
            metadata={
                "review_id": row.review_id,
                "product_name": row.product_name,
                "category": row.category,
                "rating": int(row.rating),
                "region": row.region,
                "city": row.city,
                "channel": row.channel,
                "review_date": row.review_date,
            },
        )
        for row in df.itertuples()
    ]
    vectors = embed_with_rate_limit([d.page_content for d in docs], embeddings)
    index = FAISS.from_embeddings(
        text_embeddings=list(zip([d.page_content for d in docs], vectors)),
        embedding=embeddings,  # still needed later to embed the user's question
        metadatas=[d.metadata for d in docs],
    )
    index.save_local(str(config.INDEX_DIR))
    return index


def embed_with_rate_limit(texts, embeddings, batch_size=90, wait_seconds=62):
    """
    The Gemini free tier allows ~100 embedding requests per minute, so:
      1. embed each UNIQUE text only once (many reviews repeat the same words)
      2. send them in batches of 90 and wait a minute between batches
      3. if Google still says 'quota exceeded' (429), wait and retry that batch
    """
    import time

    unique = list(dict.fromkeys(texts))  # keeps order, removes duplicates
    print(f"{len(texts)} reviews, {len(unique)} unique texts to embed")
    cache = {}
    for start in range(0, len(unique), batch_size):
        batch = unique[start : start + batch_size]
        for attempt in range(5):
            try:
                vecs = embeddings.embed_documents(batch)
                break
            except Exception as e:
                if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
                    print(f"  rate limit hit, waiting {wait_seconds}s (attempt {attempt + 1}/5)...")
                    time.sleep(wait_seconds)
                else:
                    raise
        else:
            raise RuntimeError("Still rate-limited after 5 tries. Wait a few minutes and run again.")
        cache.update(zip(batch, vecs))
        print(f"  embedded {min(start + batch_size, len(unique))}/{len(unique)}")
        if start + batch_size < len(unique):
            print(f"  waiting {wait_seconds}s for the free-tier limit...")
            time.sleep(wait_seconds)
    return [cache[t] for t in texts]


def load_index(embeddings) -> FAISS:
    # allow_dangerous_deserialization: the index file is one we created ourselves, so it is safe to load
    return FAISS.load_local(str(config.INDEX_DIR), embeddings, allow_dangerous_deserialization=True)


# ---------------------------------------------------------------------------
# 2. Retrieve
# ---------------------------------------------------------------------------
def retrieve(index: FAISS, question: str, filters: dict | None = None, k: int = config.TOP_K_REVIEWS):
    """
    filters example: {"category": "Sunscreen", "region": "South"}
    Metadata filters narrow the search BEFORE similarity ranking.
    """
    filters = {key: v for key, v in (filters or {}).items() if v}
    # fetch_k = how many candidates to check against the filter; our dataset is small, so check them all
    results = index.similarity_search_with_score(question, k=k, filter=filters or None, fetch_k=index.index.ntotal)
    if not results and filters:  # fallback: filter too strict -> search everything
        results = index.similarity_search_with_score(question, k=k)
    return [doc for doc, _score in results]


# ---------------------------------------------------------------------------
# 3. Answer with citations
# ---------------------------------------------------------------------------
RAG_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You analyse customer reviews for a beauty & personal care brand.\n"
            "Answer the question using ONLY the reviews given below.\n"
            "- Cite every claim with review IDs in square brackets, e.g. [R0012][R0450].\n"
            "- Group what customers say into 2-4 clear themes when that helps.\n"
            "- Mention ratings, regions or channels when they explain a pattern.\n"
            "- If the reviews do not answer the question, say so. Do not use outside knowledge.\n"
            "{strict_note}",
        ),
        ("human", "Question: {question}\n\nReviews:\n{context}"),
    ]
)


def format_context(docs) -> str:
    lines = []
    for d in docs:
        m = d.metadata
        lines.append(
            f"[{m['review_id']}] rating {m['rating']}/5 | {m['product_name']} | {m['city']} ({m['region']}) | "
            f"{m['channel']} | {d.page_content.split(': ', 1)[-1]}"
        )
    return "\n".join(lines)


def answer_question(question: str, llm, index: FAISS, filters: dict | None = None) -> dict:
    docs = retrieve(index, question, filters)
    if not docs:
        return {"ok": False, "answer": "No reviews matched this question.", "docs": [], "check": None}

    context = format_context(docs)
    chain = RAG_PROMPT | llm | to_text
    answer = chain.invoke({"question": question, "context": context, "strict_note": ""})

    # Hallucination check: every cited ID must be one of the reviews we actually gave the model
    retrieved_ids = {d.metadata["review_id"] for d in docs}
    check = evaluator.check_citations(answer, retrieved_ids)

    if not check["passed"]:
        # Fallback 1: retry once with a stricter instruction
        strict = (
            "IMPORTANT: your previous answer cited reviews that were not provided or had no citations. "
            f"Only these IDs exist: {', '.join(sorted(retrieved_ids))}."
        )
        answer = chain.invoke({"question": question, "context": context, "strict_note": strict})
        check = evaluator.check_citations(answer, retrieved_ids)

    if not check["passed"]:
        # Fallback 2: don't show an unreliable answer; show the raw evidence instead
        answer = (
            "I couldn't produce a fully grounded summary, so here are the most relevant reviews:\n\n"
            + context
        )
    return {"ok": True, "answer": answer, "docs": docs, "check": check}


# ---------------------------------------------------------------------------
# 4. Theme extraction (sentiment themes, claims, complaints)
# ---------------------------------------------------------------------------
THEME_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Group the customer reviews below into 4-8 themes.\n"
            "Return ONLY JSON: a list of objects with keys:\n"
            '  "theme" (short name, e.g. "Sticky in humid weather"),\n'
            '  "sentiment" ("positive" or "negative"),\n'
            '  "type" ("complaint", "praise" or "product claim"),\n'
            '  "review_ids" (list of the IDs that belong to this theme),\n'
            '  "suggested_action" (one line: what the product/brand team could do).\n'
            "Every review ID you use must appear in the input.",
        ),
        ("human", "Reviews:\n{context}"),
    ]
)


def parse_json(text: str):
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.I).strip()
    return json.loads(text)


def extract_themes(llm, category: str, region: str | None = None) -> pd.DataFrame:
    df = load_reviews()
    df = df[df["category"] == category]
    if region:
        df = df[df["region"] == region]
    if df.empty:
        return pd.DataFrame()

    context = "\n".join(
        f"[{r.review_id}] rating {r.rating}/5 | {r.region} | {r.channel} | {r.review_text}" for r in df.itertuples()
    )
    raw = (THEME_PROMPT | llm | to_text).invoke({"context": context})
    themes = parse_json(raw)

    # Counts are computed in Python from real IDs, not trusted from the LLM
    valid_ids = set(df["review_id"])
    ratings = dict(zip(df["review_id"], df["rating"]))
    rows = []
    for t in themes:
        ids = [i for i in t.get("review_ids", []) if i in valid_ids]
        if not ids:
            continue
        rows.append(
            {
                "theme": t.get("theme", ""),
                "sentiment": t.get("sentiment", ""),
                "type": t.get("type", ""),
                "reviews": len(ids),
                "share_%": round(100 * len(ids) / len(df), 1),
                "avg_rating": round(sum(ratings[i] for i in ids) / len(ids), 2),
                "suggested_action": t.get("suggested_action", ""),
                "example_ids": ", ".join(ids[:5]),
            }
        )
    return pd.DataFrame(rows).sort_values("reviews", ascending=False).reset_index(drop=True)
