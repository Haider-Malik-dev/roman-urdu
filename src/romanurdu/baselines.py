"""Two simple ways to do the same job, to see what the model adds."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence

import numpy as np

from romanurdu.distance import WordTable

# Written by hand: the usual reading of each letter or letter pair, longest first.
_START = {"aa": "آ", "a": "ا", "e": "ا", "i": "ا", "o": "او", "u": "ا"}
_END = {"a": "ا", "e": "ے", "ay": "ے", "ey": "ے", "ai": "ے", "i": "ی", "y": "ی", "u": "و"}
_LETTERS = {
    "kh": "خ",
    "gh": "غ",
    "ch": "چ",
    "sh": "ش",
    "th": "تھ",
    "ph": "پھ",
    "bh": "بھ",
    "dh": "دھ",
    "jh": "جھ",
    "zh": "ژ",
    "aa": "ا",
    "ee": "ی",
    "oo": "و",
    "ai": "ی",
    "ay": "ی",
    "au": "و",
    "ou": "و",
    "a": "",
    "b": "ب",
    "c": "ک",
    "d": "د",
    "e": "ی",
    "f": "ف",
    "g": "گ",
    "h": "ہ",
    "i": "",
    "j": "ج",
    "k": "ک",
    "l": "ل",
    "m": "م",
    "n": "ن",
    "o": "و",
    "p": "پ",
    "q": "ق",
    "r": "ر",
    "s": "س",
    "t": "ت",
    "u": "",
    "v": "و",
    "w": "و",
    "x": "کس",
    "y": "ی",
    "z": "ز",
}
_AT_START = re.compile("|".join(sorted(_START, key=len, reverse=True)))
_AT_END = re.compile(f"({'|'.join(sorted(_END, key=len, reverse=True))})$")
_INSIDE = re.compile("|".join(sorted(_LETTERS, key=len, reverse=True)))


def letter_table(word: str) -> str:
    """Replace letters one by one. Short vowels inside a word are left out, as Urdu does."""
    head = tail = ""
    if found := _AT_START.match(word):
        head, word = _START[found[0]], word[found.end() :]
    if found := _AT_END.search(word):
        word, tail = word[: found.start()], _END[found[1]]
    return head + _INSIDE.sub(lambda match: _LETTERS[match[0]], word) + tail


class NearestSpelling:
    """Look the word up in the training list, or take the closest spelling that is there.

    To keep this fast, only spellings that start with the same letter and are at most two letters
    longer or shorter are compared.
    """

    def __init__(self, pairs: Sequence[tuple[str, str]]) -> None:
        meanings: dict[str, Counter[str]] = {}
        for roman, urdu in pairs:
            meanings.setdefault(roman, Counter())[urdu] += 1
        self.answer = {roman: urdu.most_common(1)[0][0] for roman, urdu in meanings.items()}
        self._bins: dict[tuple[str, int], list[str]] = {}
        for roman in self.answer:
            self._bins.setdefault((roman[0], len(roman)), []).append(roman)
        self._tables: dict[tuple[str, int], WordTable] = {}

    def read(self, word: str) -> str:
        if word in self.answer or not word:
            return self.answer.get(word, "")
        best, nearest = 99, ""
        for change in (0, 1, -1, 2, -2):
            key = (word[0], len(word) + change)
            # A word that is n letters longer is at least n edits away.
            if key not in self._bins or best <= abs(change):
                continue
            if key not in self._tables:
                self._tables[key] = WordTable(self._bins[key])
            gaps = self._tables[key].distances(word)
            at = int(np.argmin(gaps))
            if gaps[at] < best:
                best, nearest = int(gaps[at]), self._bins[key][at]
        return self.answer.get(nearest, "")
