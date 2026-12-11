"""Settings in one place. Values come from the .env file."""

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

DB_PATH = ROOT / "data" / "shop.db"
REVIEWS_PATH = ROOT / "data" / "reviews.csv"
INDEX_DIR = ROOT / "index"  # where the FAISS vector index is saved

def _from_streamlit_secrets(name: str) -> str:
    """On Streamlit Community Cloud, keys live in the app's Secrets, not in a .env file."""
    try:
        import streamlit as st

        return str(st.secrets.get(name, ""))
    except Exception:
        return ""


GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "") or _from_streamlit_secrets("GOOGLE_API_KEY")
CHAT_MODEL = os.getenv("GEMINI_MODEL", "gemini-flash-latest")
EMBED_MODEL = os.getenv("GEMINI_EMBED_MODEL", "models/gemini-embedding-001")

# How many times the SQL agent may fix its own broken query before giving up
MAX_SQL_RETRIES = 2
# How many reviews to retrieve for a question
TOP_K_REVIEWS = 15
# Max rows of a SQL result we show the LLM when it writes the answer
MAX_ROWS_FOR_LLM = 40
