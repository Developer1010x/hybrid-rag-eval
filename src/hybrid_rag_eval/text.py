"""Tokenisation shared by BM25 and the extractive fallback."""

from __future__ import annotations

import re

_TOKEN = re.compile(r"[a-z0-9]+")

# A short, hand-picked English stopword list (no NLTK dependency).
STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "for",
        "from",
        "had",
        "has",
        "have",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "itself",
        "my",
        "no",
        "not",
        "of",
        "on",
        "or",
        "our",
        "so",
        "such",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "to",
        "too",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
    ]
)


def light_stem(token: str) -> str:
    """Crude plural folding: ``nodes``->``node``, ``policies``->``policy``.

    Deliberately minimal; a real system would use a proper stemmer or lemmatiser.
    """
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 3 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    return [light_stem(t) for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]
