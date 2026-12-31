"""Choose between the readings of a word by the words next to it."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from itertools import pairwise

import numpy as np

from romanurdu import clean
from romanurdu.model import Guess, Settings

NUMBER = "0"  # stands for every number, so that the word after "2" is more likely to be "days"
_ENDS = re.compile(r"[۔؟!?\n]|(?<!\d)\.(?!\d)")
_PART = re.compile(r"\d[\d.,:/]*|[^\s\d۔،؟!.:;()\"'/-]+")
_AT_ONCE = 1_000_000
_NONE = np.zeros(0, dtype=np.int64)


class Neighbours:
    """How often one word of the list comes right after another in a sentence."""

    def __init__(
        self,
        counts: Mapping[str, int],
        settings: Settings,
        pairs: np.ndarray = _NONE,
        times: np.ndarray = _NONE,
        numbers: int = 0,
    ) -> None:
        self.pairs = pairs  # sorted: place of the first word times `_size`, plus the second's
        self.times = times
        self.numbers = numbers
        self._place = {word: place for place, word in enumerate((*counts, NUMBER), 1)}
        self._size = len(counts) + 2
        self._count = np.array([0, *counts.values(), numbers], dtype=np.float64)
        self._alone = (self._count + settings.unlisted) / max(self._count.sum(), 1)
        # A little is taken off every pair and shared out over all words by how common they are,
        # so a pair that was never seen is unlikely and not impossible.
        self._times = np.maximum(times - settings.pair_discount, 0)
        first = pairs // self._size
        self._count = np.maximum(self._count, np.bincount(first, times, minlength=self._size))
        kept = np.bincount(first, self._times, minlength=self._size)
        self._shared = 1 - kept / np.maximum(self._count, 1)
        self._weight = settings.sharpness * settings.list_weight

    @classmethod
    def learn(
        cls, counts: Mapping[str, int], settings: Settings, lines: Iterable[str]
    ) -> Neighbours:
        """Count the pairs. Those seen once are two thirds of all, say little and are left out."""
        nothing = cls(counts, settings)
        place, size = nothing._place, nothing._size
        found: list[int] = []
        parts: list[tuple[np.ndarray, np.ndarray]] = []
        numbers = 0
        for line in lines:
            for sentence in _ENDS.split(line):
                before = 0
                for part in _PART.findall(sentence):
                    is_number = part[0].isdigit()
                    word = NUMBER if is_number else clean.urdu(part)
                    if not word:
                        continue
                    numbers += is_number
                    after = place.get(word, 0)
                    if before and after:
                        found.append(before * size + after)
                    before = after
            if len(found) >= _AT_ONCE:
                parts.append(np.unique(np.array(found, np.int64), return_counts=True))
                found = []
        parts.append(np.unique(np.array(found, np.int64), return_counts=True))
        pairs, same = np.unique(np.concatenate([p for p, _ in parts]), return_inverse=True)
        times = np.bincount(same, np.concatenate([n for _, n in parts])).astype(np.int64)
        return cls(counts, settings, pairs[times > 1], times[times > 1], numbers)

    def _step(self, first: Sequence[Guess], second: Sequence[Guess]) -> np.ndarray:
        """How much each second word gains after each first one, compared with standing alone.

        After a word that is not in the list nothing is known, so nothing is gained.
        """
        left, right = (
            np.array([self._place.get(guess.urdu, 0) for guess in guesses])
            for guesses in (first, second)
        )
        wanted = left[:, None] * self._size + right
        at = np.minimum(np.searchsorted(self.pairs, wanted), max(len(self.pairs) - 1, 0))
        times = np.zeros(wanted.shape)
        if len(self.pairs):
            times = np.where(self.pairs[at] == wanted, self._times[at], 0)
        usual = np.maximum(self._count[left], 1)[:, None] * self._alone[right]
        return self._weight * np.log(times / usual + self._shared[left][:, None])

    def weigh(self, readings: Sequence[Sequence[Guess]]) -> list[list[Guess]]:
        """The chance of every reading of every word in a row, whatever the others turn out to be.

        That is the forward-backward method: add up all ways to read the words before, all ways to
        read the words after, and multiply.
        """
        own = [np.log([guess.chance for guess in guesses]) for guesses in readings]
        steps = [self._step(first, second) for first, second in pairwise(readings)]
        before = [np.zeros(len(own[0]))]
        for scores, step in zip(own, steps, strict=False):
            before.append(_add_up((before[-1] + scores)[:, None] + step))
        after = [np.zeros(len(own[-1]))]
        for scores, step in zip(reversed(own), reversed(steps), strict=False):
            after.append(_add_up((after[-1] + scores)[:, None] + step.T))
        result = []
        for guesses, *parts in zip(readings, before, own, reversed(after), strict=True):
            scores = sum(parts)
            shares = np.exp(scores - scores.max())
            ranked = [
                Guess(guess.urdu, share)
                for guess, share in zip(guesses, (shares / shares.sum()).tolist(), strict=True)
            ]
            result.append(sorted(ranked, key=lambda guess: -guess.chance))
        return result


def rows(
    message: str, words: Sequence[clean.Token], readable: Sequence[bool]
) -> list[list[int | None]]:
    """Words that follow each other in one sentence, by their place, and None for a number.

    A word that cannot be read ends the row, like the end of a sentence.
    """
    found: list[list[int | None]] = [[]]
    end = 0
    for place, word in enumerate(words):
        between = message[end : word.start]
        if _ENDS.search(between):
            found.append([])
        if re.search(r"\d", between):
            found[-1].append(None)
        if readable[place]:
            found[-1].append(place)
        else:
            found.append([])
        end = word.start + len(word.text)
    return [row for row in found if row]


def _add_up(scores: np.ndarray) -> np.ndarray:
    """Logarithms of the sums of each column."""
    top = scores.max(axis=0)
    return top + np.log(np.exp(scores - top).sum(axis=0))
