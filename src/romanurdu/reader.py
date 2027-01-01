"""The trained reader: chunk model, Urdu word counts, and whole messages."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import BinaryIO

import numpy as np

from romanurdu import clean
from romanurdu.context import NUMBER, Neighbours, rows
from romanurdu.model import Guess, Settings, Transliterator
from romanurdu.ngram import Ngrams

CANDIDATES = 40  # readings per word that the word list may reorder
CHOICES = 20  # of those, how many the words next to it may reorder
_MARKS = str.maketrans({"?": "؟", ",": "،", ";": "؛"})
_MARK = re.compile(r"(?<!\d)[?,;]|[?,;](?!\d)")
_FULL_STOP = re.compile(r"(?<!\.)\.(?=\s|$)")


class BadModel(ValueError):
    """The file does not hold a model that this version can use."""


class Reader:
    def __init__(
        self,
        model: Transliterator,
        counts: Mapping[str, int],
        settings: Settings,
        learned_from: Sequence[str] = (),
        neighbours: Neighbours | None = None,
    ) -> None:
        self.model = model
        self.counts = counts
        self.settings = settings
        self.learned_from = tuple(learned_from)
        self.neighbours = neighbours or Neighbours(counts, settings)
        self._seen: dict[str, list[Guess]] = {}

    def rank(self, guesses: Sequence[Guess], list_weight: float | None = None) -> list[Guess]:
        """Weigh what the letters say against how common each word is in Urdu."""
        weight = self.settings.list_weight if list_weight is None else list_weight
        if not guesses:
            return []
        scores = [
            math.log(guess.chance)
            + weight * math.log(self.counts.get(guess.urdu, 0) + self.settings.unlisted)
            for guess in guesses
        ]
        top = max(scores)
        shares = [math.exp(self.settings.sharpness * (score - top)) for score in scores]
        total = sum(shares)
        ranked = [Guess(g.urdu, s / total) for g, s in zip(guesses, shares, strict=True)]
        return sorted(ranked, key=lambda guess: -guess.chance)

    def read(self, words: Sequence[str], most: int = 5) -> list[list[Guess]]:
        """Urdu spellings of single Roman words, best first, with the chance of each."""
        cleaned = [clean.roman(word) for word in words]
        new = [word for word in dict.fromkeys(cleaned) if word not in self._seen]
        for word, guesses in zip(new, self.model.read(new, CANDIDATES), strict=True):
            self._seen[word] = self.rank(guesses)
        return [self._seen[word][:most] for word in cleaned]

    def read_words(
        self, message: str, words: Sequence[clean.Token], most: int = 5
    ) -> list[list[Guess]]:
        """Readings of words in a message. The words next to each one help to choose."""
        known = [token.word if token.is_urdu else token.written for token in words]
        unknown = [t.word for t, written in zip(words, known, strict=True) if not written]
        alone = iter(self.read(unknown, CHOICES))
        readings = [[Guess(written, 1.0)] if written else next(alone) for written in known]
        fixed = [Guess(NUMBER, 1.0)]
        found: list[list[Guess]] = [[] for _ in words]
        for row in rows(message, words, [bool(guesses) for guesses in readings]):
            guesses = [fixed if place is None else readings[place] for place in row]
            for place, weighed in zip(row, self.neighbours.weigh(guesses), strict=True):
                if place is not None:
                    found[place] = weighed[:most]
        return found

    def read_message(self, message: str) -> str:
        """The message in Urdu script. Links, amounts and Urdu words stay as they are."""
        words = clean.words(message)
        parts, end = [], 0
        for token, guesses in zip(words, self.read_words(message, words, 1), strict=True):
            if token.is_urdu:
                continue
            parts.append(_punctuate(message[end : token.start]))
            parts.append(guesses[0].urdu if guesses else token.text)
            end = token.start + len(token.text)
        return "".join([*parts, _punctuate(message[end:])])

    def save(self, path: Path) -> None:
        """Plain arrays only, so opening a model file never runs code from it."""
        path.parent.mkdir(parents=True, exist_ok=True)
        # Given a name, numpy would add .npz to one without it, and an interrupted run would leave
        # half a model behind.
        partial = path.with_name(path.name + ".part")
        with partial.open("wb") as out:
            self._write(out)
        partial.replace(path)

    def _write(self, out: BinaryIO) -> None:
        grams = self.model.ngrams
        about = {**asdict(self.settings), "learned_from": self.learned_from, "size": grams.size}
        np.savez_compressed(
            out,
            about=np.array(json.dumps(about)),
            codes=self.model.codes,
            usage=self.model.usage,
            keys=grams.keys,
            logp=grams.logp,
            target=grams.target,
            shorter=grams.shorter,
            leave=grams.leave,
            words=np.array("\n".join(self.counts)),
            counts=np.array(list(self.counts.values()), dtype=np.int64),
            pairs=self.neighbours.pairs,
            times=self.neighbours.times,
            numbers=self.neighbours.numbers,
        )

    @classmethod
    def load(cls, path: Path) -> Reader:
        try:
            return cls._read(path)
        except Exception as error:  # a file that is cut short or not a model can raise anything
            raise BadModel(f"{path} is not a model this version can read") from error

    @classmethod
    def _read(cls, path: Path) -> Reader:
        with np.load(path, allow_pickle=False) as saved:
            about = json.loads(str(saved["about"]))
            learned_from, size = about.pop("learned_from"), about.pop("size")
            grams = Ngrams(
                size, *(saved[k] for k in ("keys", "logp", "target", "shorter", "leave"))
            )
            words = str(saved["words"])
            counts = dict(
                zip(words.split("\n") if words else [], saved["counts"].tolist(), strict=True)
            )
            model = Transliterator(saved["codes"], saved["usage"], grams)
            settings = Settings(**about)
            seen = (saved["pairs"], saved["times"], int(saved["numbers"]))
        return cls(model, counts, settings, learned_from, Neighbours(counts, settings, *seen))


def _punctuate(text: str) -> str:
    """Urdu punctuation between words, but not in a link, a number or "Rs."."""
    parts, end = [], 0
    for found in clean.AS_IS.finditer(text):
        parts += [_urdu_marks(text[end : found.start()]), found[0]]
        end = found.end()
    return "".join([*parts, _urdu_marks(text[end:])])


def _urdu_marks(text: str) -> str:
    return _FULL_STOP.sub("۔", _MARK.sub(lambda mark: mark[0].translate(_MARKS), text))
