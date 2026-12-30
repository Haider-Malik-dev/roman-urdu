"""Find a word in a pile of messages, however it was spelled and in either script."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Sequence

from romanurdu.model import Transliterator

# Urdu letters that sound the same to most speakers, so a Roman spelling cannot tell them apart.
SOUND_ALIKE = str.maketrans(
    {
        "ث": "س",
        "ص": "س",
        "ذ": "ز",
        "ض": "ز",
        "ظ": "ز",
        "ژ": "ز",
        "ط": "ت",
        "ح": "ہ",
        "ھ": "ہ",
        "ۃ": "ہ",
        "آ": "ا",
        "ع": "ا",
        "ں": "ن",
        "ق": "ک",
        "ے": "ی",
        "ئ": "ی",
        "ؤ": "و",
        "ء": "",
    }
)
SIMILAR = 0.15  # from `romanurdu tune search`
READINGS = 10

Word = tuple[str, bool]  # a cleaned word, and whether it is in Urdu script


def sound(word: str) -> str:
    return word.translate(SOUND_ALIKE)


class Index:
    """Words as weighted sets of sounds: what a Roman word may say, or what an Urdu word does."""

    def __init__(self, model: Transliterator, words: Iterable[Word]) -> None:
        self.model = model
        self._sounds: dict[Word, dict[str, float]] = {}
        self._holders: dict[str, list[tuple[Word, float]]] = defaultdict(list)
        self.words = list(dict.fromkeys(words))
        for word, sounds in zip(self.words, self.sounds(self.words), strict=True):
            self._sounds[word] = sounds
            for key, weight in sounds.items():
                self._holders[key].append((word, weight))

    def sounds(self, words: Sequence[Word]) -> list[dict[str, float]]:
        """Square roots of the chances, so a word compared with itself scores one."""
        roman = [word for word in words if not word[1] and word not in self._sounds]
        readings = dict(
            zip(roman, self.model.read([text for text, _ in roman], READINGS), strict=True)
        )
        found = []
        for word in words:
            if word in self._sounds:
                found.append(self._sounds[word])
                continue
            chances: dict[str, float] = defaultdict(float)
            if word[1]:
                chances[sound(word[0])] = 1.0
            for guess in readings.get(word, ()):
                chances[sound(guess.urdu)] += guess.chance
            found.append({key: math.sqrt(chance) for key, chance in chances.items()})
        return found

    def find(self, queries: Sequence[Word], similar: float = SIMILAR) -> list[dict[Word, float]]:
        """For every query, the words that sound alike and how much, best first."""
        results = []
        for query, sounds in zip(queries, self.sounds(queries), strict=True):
            scores: dict[Word, float] = defaultdict(float)
            for key, weight in sounds.items():
                for word, other in self._holders.get(key, ()):
                    scores[word] += weight * other
            if query in self._sounds:
                scores[query] = 1.0
            matches = [(word, score) for word, score in scores.items() if score >= similar]
            results.append(dict(sorted(matches, key=lambda match: -match[1])))
        return results
