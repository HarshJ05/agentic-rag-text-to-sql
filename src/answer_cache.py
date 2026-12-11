"""
Answer cache: if the same question was answered successfully before, return that answer instantly.

Why: Gemini's free tier is sometimes overloaded and a single answer can take minutes.
Brand managers ask the same questions again and again ("top products this month"),
so re-using a recent answer saves time and API cost. In production the cache would be
cleared whenever the sales data refreshes. Delete data/answer_cache.pkl to clear it.
"""

import pickle
import re

from src import config

CACHE_PATH = config.ROOT / "data" / "answer_cache.pkl"


def _key(question: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", question.lower()).strip()


def _load() -> dict:
    try:
        with open(CACHE_PATH, "rb") as f:
            return pickle.load(f)
    except Exception:
        return {}


def get(question: str):
    return _load().get(_key(question))


def put(question: str, result: dict):
    data = _load()
    data[_key(question)] = result
    try:
        with open(CACHE_PATH, "wb") as f:
            pickle.dump(data, f)
    except Exception:
        pass
