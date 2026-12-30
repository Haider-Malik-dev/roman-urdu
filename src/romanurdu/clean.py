"""One form for every word, in both scripts."""

from __future__ import annotations

import re
import unicodedata

LATIN = "abcdefghijklmnopqrstuvwxyz"
URDU = "اآبپتٹثجچحخدڈذرڑزژسشصضطظعغفقکگلمنںوؤہھۃءیئے"

# Arabic keyboards write some Urdu letters with a different code. They look the same to a reader.
_SAME_LETTER = str.maketrans(
    {
        "ي": "ی",
        "ى": "ی",
        "ك": "ک",
        "ه": "ہ",
        "ە": "ہ",
        "ة": "ۃ",
        "ۂ": "ہ",
        "ۀ": "ہ",
        "أ": "ا",
        "إ": "ا",
        "ٱ": "ا",
        "ۓ": "ئے",
    }
)
_NOT_URDU = re.compile(f"[^{URDU}]")
_NOT_LATIN = re.compile("[^a-z]")
_STRETCHED = re.compile(r"(.)\1{2,}")


def urdu(word: str) -> str:
    """Urdu letters only, without vowel marks, with Arabic look-alikes turned into Urdu ones."""
    return _NOT_URDU.sub("", unicodedata.normalize("NFC", word).translate(_SAME_LETTER))


def roman(word: str) -> str:
    """Letters a to z only. "Bohaaaat" and "bohaat" become the same word."""
    word = unicodedata.normalize("NFKD", word).lower()
    return _STRETCHED.sub(r"\1\1", _NOT_LATIN.sub("", word))
