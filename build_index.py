"""
Step 2 of setup: embeds every review and saves the FAISS index to the index/ folder.
Run once (and again if you change data/reviews.csv):

    python build_index.py
"""

from src import config
from src.llm import get_embeddings
from src.review_rag import build_index

if __name__ == "__main__":
    print("Embedding reviews with", config.EMBED_MODEL, "... (takes 1-2 minutes on the free tier)")
    index = build_index(get_embeddings())
    print(f"Done. {index.index.ntotal} reviews saved to {config.INDEX_DIR}")
