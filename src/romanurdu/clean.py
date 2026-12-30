"""One form for every word, in both scripts."""

from __future__ import annotations

import re
import unicodedata
from typing import NamedTuple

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
LINK = re.compile(r"\S+@\S+|(?:https?://|www\.)\S+")
_WORD = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*")


class Token(NamedTuple):
    text: str
    start: int
    word: str
    is_urdu: bool


def urdu(word: str) -> str:
    """Urdu letters only, without vowel marks, with Arabic look-alikes turned into Urdu ones."""
    return _NOT_URDU.sub("", unicodedata.normalize("NFC", word).translate(_SAME_LETTER))


def roman(word: str) -> str:
    """Letters a to z only. "Bohaaaat" and "bohaat" become the same word."""
    word = unicodedata.normalize("NFKD", word).lower()
    return _STRETCHED.sub(r"\1\1", _NOT_LATIN.sub("", word))


def tokens(message: str) -> list[Token]:
    """Words of a message with their place in it. Links, addresses and numbers are left out."""
    hidden = LINK.sub(lambda match: " " * len(match[0]), message)
    found = []
    for match in _WORD.finditer(hidden):
        if word := roman(match[0]):
            found.append(Token(match[0], match.start(), word, False))
        elif word := urdu(match[0]):
            found.append(Token(match[0], match.start(), word, True))
    return found
