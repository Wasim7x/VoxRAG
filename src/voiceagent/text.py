"""Small text helpers shared by retrieval, routing and guards."""

from __future__ import annotations

import re
import unicodedata

WORD_RE = re.compile(r"[a-z0-9ऀ-ॿ]+", re.IGNORECASE)
DEVANAGARI_RE = re.compile(r"[ऀ-ॿ]")

STOPWORDS = frozenset(
    [
        "a",
        "an",
        "the",
        "and",
        "or",
        "but",
        "if",
        "then",
        "so",
        "to",
        "of",
        "in",
        "on",
        "at",
        "by",
        "for",
        "with",
        "from",
        "as",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "it",
        "its",
        "this",
        "that",
        "these",
        "those",
        "there",
        "here",
        "what",
        "which",
        "who",
        "whom",
        "whose",
        "when",
        "where",
        "why",
        "how",
        "do",
        "does",
        "did",
        "doing",
        "have",
        "has",
        "had",
        "having",
        "i",
        "me",
        "my",
        "we",
        "our",
        "you",
        "your",
        "he",
        "she",
        "they",
        "them",
        "their",
        "his",
        "her",
        "can",
        "could",
        "would",
        "should",
        "will",
        "shall",
        "may",
        "might",
        "must",
        "not",
        "no",
        "yes",
        "than",
        "too",
        "very",
        "just",
        "also",
        "about",
        "into",
        "over",
        "after",
        "before",
        "up",
        "down",
        "out",
        "any",
        "all",
        "some",
        "each",
        "such",
        "only",
        "own",
        "same",
        "other",
        "more",
        "most",
        "few",
        "both",
        "again",
        "further",
        "once",
        "please",
        "tell",
        "me",
        "know",
        "want",
        "need",
        "get",
    ]
)

# Common Hinglish function words (Roman script). Used for language style detection and as
# stopwords in overlap checks.
HINGLISH_WORDS = frozenset(
    [
        "hai",
        "hain",
        "hoga",
        "hogi",
        "kya",
        "kyun",
        "kaise",
        "kitna",
        "kitne",
        "kitni",
        "kab",
        "kahan",
        "kaun",
        "mera",
        "meri",
        "mere",
        "mujhe",
        "muje",
        "mein",
        "aap",
        "aapka",
        "aapki",
        "aapke",
        "tum",
        "tumhara",
        "uska",
        "uski",
        "uske",
        "iska",
        "iski",
        "iske",
        "woh",
        "yeh",
        "nahi",
        "nahin",
        "haan",
        "ka",
        "ki",
        "ke",
        "ko",
        "se",
        "aur",
        "bhi",
        "toh",
        "tha",
        "thi",
        "karo",
        "karna",
        "karke",
        "kare",
        "karein",
        "karu",
        "chahiye",
        "sakta",
        "sakti",
        "sakte",
        "batao",
        "bataiye",
        "bolo",
        "bhai",
        "abhi",
        "pehle",
        "pichla",
        "pichli",
        "pichle",
        "kuch",
        "bahut",
        "liye",
        "wala",
        "wali",
        "wale",
        "raha",
        "rahi",
        "rahe",
        "gaya",
        "gayi",
        "diya",
        "dijiye",
        "lena",
        "dena",
        "hota",
        "hoti",
        "agar",
        "lekin",
        "matlab",
        "milta",
        "milega",
        "lagti",
        "rehte",
    ]
)


def tokenize(text: str) -> list[str]:
    return [t.lower() for t in WORD_RE.findall(text)]


def content_words(text: str) -> list[str]:
    return [t for t in tokenize(text) if t not in STOPWORDS and t not in HINGLISH_WORDS and len(t) > 1]


def detect_style(text: str) -> str:
    """Return 'hinglish' for Hindi or Roman Hinglish input, else 'en'."""
    if DEVANAGARI_RE.search(text):
        return "hinglish"
    tokens = tokenize(text)
    if not tokens:
        return "en"
    hits = sum(1 for t in tokens if t in HINGLISH_WORDS)
    # Two or more Hinglish markers, or a high share in short utterances.
    if hits >= 2 or (hits >= 1 and hits / len(tokens) >= 0.25):
        return "hinglish"
    return "en"


def normalise_number(token: str) -> str:
    """'2,999.00' -> '2999', '1.50' -> '1.5'."""
    t = token.replace(",", "")
    if "." in t:
        t = t.rstrip("0").rstrip(".")
    return t


def strip_control_chars(text: str) -> str:
    """Remove zero-width, bidi and other control characters (keeps newlines and tabs)."""
    out = []
    for ch in text:
        if ch in "\n\t":
            out.append(ch)
            continue
        cat = unicodedata.category(ch)
        if cat in ("Cc", "Cf"):
            continue
        out.append(ch)
    return "".join(out)
