"""Read a Roman word as Urdu: every way to cut it into chunks, scored together."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, fields

import numpy as np

from romanurdu import align
from romanurdu.ngram import END, START, Ngrams, fit

BEAM = 40
OPTIONS = 14  # how many readings of one Roman chunk are tried
_MIX = np.uint64(1099511628211)


@dataclass(frozen=True)
class Guess:
    urdu: str
    chance: float


@dataclass(frozen=True)
class Settings:
    """Chosen on the validation words and sentences, see `romanurdu tune`."""

    order: int = 5
    discount: float = 0.75
    keep: float = 0.0
    mined_share: float = 0.3
    mined_weight: float = 0.3
    list_weight: float = 0.0
    unlisted: float = 0.5
    sharpness: float = 1.0


@dataclass
class _Paths:
    """Unfinished readings. Each one points back at the reading it was made from."""

    word: np.ndarray
    state: np.ndarray
    score: np.ndarray
    text: np.ndarray  # a number that depends only on the Urdu letters so far
    back: np.ndarray
    chunk: np.ndarray

    def take(self, rows: np.ndarray) -> _Paths:
        return _Paths(*(getattr(self, field.name)[rows] for field in fields(self)))


def _join(parts: list[_Paths]) -> _Paths:
    return _Paths(
        *(np.concatenate([getattr(p, field.name) for p in parts]) for field in fields(_Paths))
    )


def _merge(paths: _Paths, with_state: bool) -> _Paths:
    """Add up readings that wrote the same letters, and keep the best one's way back."""
    keys = (paths.state, paths.text, paths.word) if with_state else (paths.text, paths.word)
    order = np.lexsort((-paths.score, *keys))
    paths = paths.take(order)
    new = np.ones(len(order), dtype=bool)
    new[1:] = (paths.word[1:] != paths.word[:-1]) | (paths.text[1:] != paths.text[:-1])
    if with_state:
        new[1:] |= paths.state[1:] != paths.state[:-1]
    first = np.flatnonzero(new)
    best = np.repeat(paths.score[first], np.diff(np.append(first, len(order))))
    total = np.log(np.add.reduceat(np.exp(paths.score - best), first))
    kept = paths.take(first)
    kept.score = kept.score + total
    return kept


def _prune(paths: _Paths, most: int) -> _Paths:
    order = np.lexsort((-paths.score, paths.word))
    word = paths.word[order]
    first = np.flatnonzero(np.append(True, word[1:] != word[:-1]))
    rank = np.arange(len(word)) - np.repeat(first, np.diff(np.append(first, len(word))))
    return paths.take(order[rank < most])


class Transliterator:
    def __init__(self, codes: np.ndarray, usage: np.ndarray, ngrams: Ngrams) -> None:
        self.ngrams = ngrams
        self.codes = codes
        self.usage = usage
        self.chunks = [align.decode(int(code)) for code in codes]
        readings: dict[str, list[int]] = {}
        for number in np.argsort(-usage, kind="stable"):
            readings.setdefault(self.chunks[number][0], []).append(int(number) + 2)
        self.readings = {r: np.array(g[:OPTIONS]) for r, g in readings.items()}
        self.letters = [""] * 2 + [urdu for _, urdu in self.chunks]
        # For the running number of a text: multiply by one power per letter, then add.
        self._shift = np.array([int(_MIX) ** len(t) % 2**64 for t in self.letters], np.uint64)
        self._add = np.array([self._number(t) for t in self.letters], np.uint64)

    @staticmethod
    def _number(text: str) -> int:
        value = 0
        for letter in text:
            value = (value * int(_MIX) + ord(letter)) % 2**64
        return value

    @classmethod
    def train(
        cls, pairs: Sequence[tuple[str, str]], weight: np.ndarray, settings: Settings
    ) -> Transliterator:
        """Learn the chunks on the pairs with full weight, then cut and count all of them."""
        trusted = [pair for pair, w in zip(pairs, weight, strict=True) if w >= 1]
        chance = align.learn(trusted or pairs)
        chunks, fit_ = align.split(pairs, chance)
        good = np.isfinite(fit_)
        return cls.count(chunks[good], weight[good], settings)

    @classmethod
    def count(cls, chunks: np.ndarray, weight: np.ndarray, settings: Settings) -> Transliterator:
        codes, numbers = np.unique(chunks[chunks >= 0], return_inverse=True)
        rows = np.full(chunks.shape, -1, dtype=np.int64)
        rows[chunks >= 0] = numbers + 2
        usage = np.bincount(numbers, np.repeat(weight, (chunks >= 0).sum(axis=1)))
        ngrams = fit(rows, weight, len(codes) + 2, settings.order, settings.discount, settings.keep)
        return cls(codes, usage, ngrams)

    def read(self, words: Sequence[str], most: int = 10, beam: int = BEAM) -> list[list[Guess]]:
        """The most likely Urdu spellings of cleaned Roman words, best first."""
        found: list[list[Guess]] = []
        for start in range(0, len(words), 256):
            found += self._read(words[start : start + 256], most, beam)
        return found

    def _read(self, words: Sequence[str], most: int, beam: int) -> list[list[Guess]]:
        longest = max((len(word) for word in words), default=0)
        pools: list[list[_Paths]] = [[] for _ in range(longest + 1)]
        real = np.array([i for i, word in enumerate(words) if word], dtype=np.int64)
        results: list[list[Guess]] = [[] for _ in words]
        if not len(real):
            return results
        zero = np.zeros(len(real))
        pools[0].append(
            _Paths(
                real,
                np.full(len(real), self.ngrams.start),
                zero,
                zero.astype(np.uint64),
                np.full(len(real), -1),
                np.full(len(real), START),
            )
        )
        lengths = np.array([len(word) for word in words])
        history: list[_Paths] = []
        offset = 0
        finals: list[_Paths] = []
        for position in range(longest + 1):
            if not pools[position]:
                continue
            paths = _prune(_merge(_join(pools[position]), with_state=True), beam)
            pools[position] = []
            history.append(paths)
            here = offset + np.arange(len(paths.word))
            offset += len(here)
            ended = lengths[paths.word] == position
            if ended.any():
                done = paths.take(np.flatnonzero(ended))
                done.back = here[ended]
                logp, _ = self.ngrams.step(done.state, np.full(len(done.word), END))
                done.score = done.score + logp
                finals.append(done)
            for reach in (1, 2, 3):
                options: list[np.ndarray] = []
                for word in words:
                    piece = word[position : position + reach]
                    options.append(
                        self.readings.get(piece, _NONE) if len(piece) == reach else _NONE
                    )
                counts = np.array([len(o) for o in options])
                starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
                times = counts[paths.word]
                if not times.sum():
                    continue
                source = np.repeat(np.arange(len(times)), times)
                run = np.arange(len(source)) - np.repeat(np.cumsum(times) - times, times)
                chunk = np.concatenate(options)[starts[paths.word][source] + run]
                logp, state = self.ngrams.step(paths.state[source].astype(np.int64), chunk)
                pools[position + reach].append(
                    _Paths(
                        paths.word[source],
                        state,
                        paths.score[source] + logp,
                        paths.text[source] * self._shift[chunk] + self._add[chunk],
                        here[source],
                        chunk,
                    )
                )
        if not finals:
            return results
        done = _merge(_join(finals), with_state=False)
        highest = np.full(len(words), -np.inf)
        np.maximum.at(highest, done.word, done.score)
        share = np.exp(done.score - highest[done.word])
        share /= np.bincount(done.word, share, minlength=len(words))[done.word]
        done.score = share
        done = _prune(done, most)
        chunk = np.concatenate([paths.chunk for paths in history])
        back = np.concatenate([paths.back for paths in history])
        for word, share_, at in zip(
            done.word.tolist(), done.score.tolist(), done.back.tolist(), strict=True
        ):
            letters = []
            while at >= 0:
                letters.append(self.letters[chunk[at]])
                at = int(back[at])
            results[word].append(Guess("".join(reversed(letters)), share_))
        return results


_NONE = np.zeros(0, dtype=np.int64)
