"""Khmer text normalization and tokenization for keyword search.

Khmer has no spaces between words, so instead of a word segmenter we split
text into Khmer Character Clusters (KCC, roughly orthographic syllables) and
index cluster unigrams + bigrams. Bigrams act like short phrases and give most
of the precision of word-level matching without any model.
"""
from __future__ import annotations

import re
import unicodedata

KH_DIGITS = str.maketrans("០១២៣៤៥៦៧៨៩", "0123456789")

# One Khmer cluster: base consonant / independent vowel, then any number of
# subscripts (coeng + consonant), dependent vowels and diacritic signs.
_KCC = r"[ក-ឳ](?:្[ក-ឳ]|[឴-៑៓៝])*"
TOKEN_RE = re.compile(rf"{_KCC}|[0-9]+|[a-z]+")

# Coeng-ro typed before another subscript: ស្រ្ត -> ស្ត្រ (canonical order)
_COENG_RO = re.compile("្រ្([ក-ឳ])")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = text.replace("​", "").replace("‌", "").replace("‍", "")
    text = text.replace("ឲ", "ឱ")          # ឲ -> ឱ  (ឲ្យ / ឱ្យ)
    text = _COENG_RO.sub("្\\1្រ", text)
    text = text.translate(KH_DIGITS)
    return text.lower()


def clusters(text: str) -> list[str]:
    return TOKEN_RE.findall(normalize(text))


def tokenize(text: str) -> list[str]:
    """Unigram clusters + bigrams of adjacent clusters (within a run of text)."""
    norm = normalize(text)
    toks: list[str] = []
    # bigrams only inside a contiguous run (don't join across spaces/punctuation)
    for run in re.split(r"[^ក-៿0-9a-z]+", norm):
        cs = TOKEN_RE.findall(run)
        toks.extend(cs)
        toks.extend(a + "_" + b for a, b in zip(cs, cs[1:]))
    return toks


if __name__ == "__main__":
    import sys
    s = " ".join(sys.argv[1:]) or "ច្បាប់ស្តីពីការរៀបចំអង្គការតុលាការ មាត្រា ១២"
    print(clusters(s))
    print(tokenize(s))
