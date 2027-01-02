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
# Set phrases from Arabic. Typed by sound they have many spellings, and word by word the greeting
# came out as "Islam".
_SALAM = r"[au]s+[\s-]?s?a*la+m+"
_ALAIKUM = r"al+[aei]*[iy]*k[uo]*m"
_ALLAH = r"[\s-]?[au]?l+a+h\b"
_PHRASES = {
    rf"{_SALAM}[\s-]*(?:[aou]a?[\s-]*)?{_ALAIKUM}": "السلام علیکم",
    rf"(?:wa?|o)[\s-]?{_ALAIKUM}[\s-]*(?:{_SALAM}|salaa?m)": "وعلیکم السلام",
    rf"in[\s-]?sha+{_ALLAH}": "ان شاء اللہ",
    rf"ma+[\s-]?sha+{_ALLAH}": "ماشاء اللہ",
    rf"jaza+k{_ALLAH}": "جزاک اللہ",
    rf"subha+n{_ALLAH}": "سبحان اللہ",
    r"al[\s-]?ham[dt]u?[\s-]?l+il+a+h": "الحمد للہ",
    r"bis[\s-]?mil+a+h": "بسم اللہ",
    r"wa?[\s-]?rah?matul+a+h[iu]?": "ورحمۃ اللہ",
    r"wa?[\s-]?bara?ka+tuh[ou]?": "وبرکاتہ",
}
_PHRASE = re.compile("|".join(rf"(\b{spelling}\b)" for spelling in _PHRASES), re.IGNORECASE)
# "SMS" is said letter by letter and is written that way too. With a vowel in it, a word in capitals
# can also be one that somebody stresses ("ABHI chahiye"), so those come from a list.
_NAMES = (
    "اے بی سی ڈی ای ایف جی ایچ آئی جے کے ایل ایم این او پی کیو آر ایس ٹی یو وی ڈبلیو ایکس وائی زیڈ"
)
_LETTER_NAMES = dict(zip(LATIN, _NAMES.split(), strict=True))
_KNOWN = r"(?i:atm|cctv|cnic|otp|ptcl|sms|tv|usb)"
# Chats leave the vowels out of common words, and "BHT zyada" is a stressed "bohat", not letters.
_CLIPPED = (
    "BHR|BHT|BS|DR|GHR|HM+|HN|JB|JLD|KB|KCH|KHTM|KR|KRN|KYN|LKN|MGR|MJH|MJHY|MR|MRS|MSG|NH|NHN|PHR"
    "|PLS|PLZ|RH|RHN|SB|SHB|SHKR|SMJH|SRF|THK|THX|TM|WRN|YR|ZRR"
)
_SPELLED = re.compile(rf"\b{_KNOWN}\b")
_SPELLED_IN_CAPITALS = re.compile(
    rf"\b(?:{_KNOWN}|(?!(?:{_CLIPPED})\b)[B-DF-HJ-NP-TV-Z]{{2,5}}|A[CI]|AP[IK]|[BM]A|BISP|CEO|DHA"
    r"|F[BI]A|FIR|IBAN|ICU|I[DT]|IELTS|IMEI|IMF|LED|MNA|MPA|NICOP|PIA|UAE|UK|UPS|USA)\b"
)
# A short vowel is a mark on a letter, as in "اُس". Python does not count marks as part of a word.
_LETTER = r"[^\W\d_][\u0300-\u036f\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06ed]*"
_WORD = re.compile(rf"(?:{_LETTER})+(?:['’](?:{_LETTER})+)*")


class Token(NamedTuple):
    text: str
    start: int
    word: str
    is_urdu: bool
    written: str = ""  # in Urdu script, where that is known without reading the letters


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
    """The tokens of a message without units and amounts. A set phrase is one token."""
    # Where everything is in capitals, they say nothing.
    pattern = _SPELLED_IN_CAPITALS if re.search("[a-z]", message) else _SPELLED
    spelled = {match.start(): match[0] for match in pattern.finditer(message)}
    keep = [match.span() for match in AS_IS.finditer(message)]
    phrases = [
        Token(
            match[0],
            match.start(),
            roman(match[0]),
            False,
            [*_PHRASES.values()][match.lastindex - 1],
        )
        for match in _PHRASE.finditer(message)
        if not any(start < match.end() and match.start() < end for start, end in keep)
    ]
    keep += [(phrase.start, phrase.start + len(phrase.text)) for phrase in phrases]
    single = [
        token._replace(written=" ".join(_LETTER_NAMES[letter] for letter in token.word))
        if spelled.get(token.start) == token.text
        else token
        for token in tokens(message)
        if not any(start <= token.start < end for start, end in keep)
    ]
    return sorted([*single, *phrases], key=lambda token: token.start)
