"""Text normaliser shared by the ASR evaluations (references and hypotheses go through the same steps):
lower case, no punctuation, digits to words (with years read in pairs), ordinals, decimals, a few
abbreviations. Also a WER helper (jiwer)."""

from __future__ import annotations

import re

ONES = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
]
TENS = ["_", "_", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
ORDINAL = {"1st": "first", "2nd": "second", "3rd": "third", "4th": "fourth", "5th": "fifth", "10th": "tenth"}
ABBREV = {"mr": "mister", "mrs": "missus", "dr": "doctor", "st": "saint", "%": " percent"}


def int_words(n: int) -> str:
    if n < 20:
        return ONES[n]
    if n < 100:
        return TENS[n // 10] + ("" if n % 10 == 0 else " " + ONES[n % 10])
    if n < 1000:
        return ONES[n // 100] + " hundred" + ("" if n % 100 == 0 else " " + int_words(n % 100))
    if 1100 <= n <= 1999 and n % 100 != 0:  # years are read in pairs
        return int_words(n // 100) + " " + (int_words(n % 100) if n % 100 >= 10 else "o " + ONES[n % 100])
    for size, word in ((10**9, "billion"), (10**6, "million"), (1000, "thousand")):
        if n >= size:
            rest = n % size
            return int_words(n // size) + " " + word + ("" if rest == 0 else " " + int_words(rest))
    return str(n)


def normalise(text: str) -> str:
    t = text.lower().replace("-", " ")
    t = re.sub(r"\b(\d+)(st|nd|rd|th)\b", lambda m: ORDINAL.get(m.group(0), m.group(1)), t)
    t = re.sub(r"(\d),(\d{3})", r"\1\2", t)
    t = re.sub(
        r"(\d+)\.(\d+)", lambda m: f"{m.group(1)} point {' '.join(ONES[int(d)] for d in m.group(2))}", t
    )
    t = re.sub(r"\d+", lambda m: f" {int_words(int(m.group(0)))} ", t)
    t = t.replace("%", " percent")
    t = re.sub(r"[^a-z' ]+", " ", t)
    words = [ABBREV.get(w, w) for w in t.replace("'", "").split()]
    return " ".join(words)


def wer(refs: list[str], hyps: list[str]) -> float:
    import jiwer

    pairs = [(r, h) for r, h in zip(refs, hyps, strict=True) if r]
    return round(float(jiwer.wer([r for r, _ in pairs], [h or "<empty>" for _, h in pairs])), 4)
