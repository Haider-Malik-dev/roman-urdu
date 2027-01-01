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
# Not Urdu words, though they are in Roman letters: "5kg", "5 pm", "3rd", "Rs. 500", "B-12", "b4".
_UNITS = "kg|gm|mg|km|cm|mm|ml|ltr|am|pm|hrs?|mins?|gb|mb"
# With a space before them these could be words: "2 m", "3 k baad" (after 3).
_JOINED_UNITS = "g|m|l|tb|k|st|nd|rd|th"
_CODES = r"(?:[a-z]|(?-i:[A-Z]{2,5}))-\d[\w/]*|\d+-[a-z]|[a-z]{1,3}\d\w*"
AS_IS = re.compile(
    rf"{LINK.pattern}|(?<![\d.,])[\d.,]*\d(?:\s?(?:{_UNITS})|(?:{_JOINED_UNITS}))\b"
    r"|\b(?:rs|pkr)\b\.?(?=\s*\d)|\b(?:rs|pkr)(?=\d)|(?<=\d)\s?(?:rs|pkr)\b\.?(?!\w)"
    rf"|\b(?:{_CODES})\b(?!,\d)",
    re.IGNORECASE,
)
# A short vowel is a mark on a letter, as in "اُس". Python does not count marks as part of a word.
_LETTER = r"[^\W\d_][\u0300-\u036f\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06ed]*"
_WORD = re.compile(rf"(?:{_LETTER})+(?:['’](?:{_LETTER})+)*")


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


def words(message: str) -> list[Token]:
    """The tokens of a message without units and amounts."""
    keep = [match.span() for match in AS_IS.finditer(message)]
    return [
        token
        for token in tokens(message)
        if not any(start <= token.start < end for start, end in keep)
    ]
