"""Learn which Roman letters stand for which Urdu letters, from word pairs alone (EM)."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np

from romanurdu.clean import LATIN, URDU

# How many Roman and how many Urdu letters one chunk may hold. Every chunk has a Roman side, so
# reading a word from left to right always moves forward.
SHAPES = ((1, 0), (1, 1), (2, 1), (3, 1), (1, 2))
R, U = len(LATIN) + 1, len(URDU) + 1  # 0 is kept free, so chunks of different length differ
SIZES = [R**a * U**b for a, b in SHAPES]
OFFSETS = np.concatenate([[0], np.cumsum(SIZES)])
CODES = int(OFFSETS[-1])

_LATIN_ID = {letter: i for i, letter in enumerate(LATIN, 1)}
_URDU_ID = {letter: i for i, letter in enumerate(URDU, 1)}


def encode_roman(word: str) -> int:
    code = 0
    for letter in word:
        code = code * R + _LATIN_ID[letter]
    return code


def decode(code: int) -> tuple[str, str]:
    """The Roman and Urdu letters of a chunk code."""
    shape = int(np.searchsorted(OFFSETS, code, side="right")) - 1
    a, b = SHAPES[shape]
    rest, urdu = divmod(code - int(OFFSETS[shape]), U**b)
    left, right = "", ""
    for _ in range(a):
        rest, letter = divmod(rest, R)
        left = LATIN[letter - 1] + left
    for _ in range(b):
        urdu, letter = divmod(urdu, U)
        right = URDU[letter - 1] + right
    return left, right


@dataclass
class Group:
    """Pairs with the same two lengths, so one array operation handles all of them."""

    rows: np.ndarray
    roman: np.ndarray  # pairs x m
    urdu: np.ndarray  # pairs x n

    def code(self, i: int, j: int, shape: int) -> np.ndarray:
        """Chunk codes for a chunk of this shape that ends after letters i and j."""
        a, b = SHAPES[shape]
        code = np.zeros(len(self.rows), dtype=np.int64)
        for k in range(i - a, i):
            code = code * R + self.roman[:, k]
        for k in range(j - b, j):
            code = code * U + self.urdu[:, k]
        return code + OFFSETS[shape]


def _groups(pairs: Sequence[tuple[str, str]], most: int = 20000) -> Iterator[Group]:
    rows = defaultdict(list)
    for row, (roman, urdu) in enumerate(pairs):
        if roman and len(urdu) <= 2 * len(roman):
            rows[len(roman), len(urdu)].append(row)
    for members in rows.values():
        for start in range(0, len(members), most):
            part = members[start : start + most]
            yield Group(
                np.array(part),
                np.array([[_LATIN_ID[c] for c in pairs[r][0]] for r in part], dtype=np.int64),
                np.array([[_URDU_ID[c] for c in pairs[r][1]] for r in part], dtype=np.int64),
            )


def _steps(m: int, n: int) -> Iterator[tuple[int, int, int, int, int]]:
    """Every way to end a chunk at (i, j) that can still reach the end of both words."""
    for i in range(1, m + 1):
        for j in range(max(0, n - 2 * (m - i)), min(n, 2 * i) + 1):
            for shape, (a, b) in enumerate(SHAPES):
                if i >= a and j >= b:
                    yield i, j, shape, i - a, j - b


def learn(pairs: Sequence[tuple[str, str]], rounds: int = 8) -> np.ndarray:
    """The probability of every chunk code, after some rounds of EM from an even start."""
    chance = np.concatenate([np.full(size, 1 / size / len(SIZES)) for size in SIZES])
    groups = list(_groups(pairs))
    for _ in range(rounds):
        counts = np.zeros(CODES)
        for group in groups:
            m, n = group.roman.shape[1], group.urdu.shape[1]
            forward = np.zeros((m + 1, n + 1, len(group.rows)))
            backward = np.zeros_like(forward)
            forward[0, 0] = backward[m, n] = 1
            steps = [
                (i, j, x, y, code, chance[code])
                for i, j, shape, x, y in _steps(m, n)
                for code in (group.code(i, j, shape),)
            ]
            for i, j, x, y, _, p in steps:
                forward[i, j] += forward[x, y] * p
            for i, j, x, y, _, p in reversed(steps):
                backward[x, y] += backward[i, j] * p
            total = forward[m, n]
            scale = np.divide(1, total, out=np.zeros_like(total), where=total > 0)
            for i, j, x, y, code, p in steps:
                np.add.at(counts, code, forward[x, y] * p * backward[i, j] * scale)
        chance = counts / counts.sum()
    return chance


def split(pairs: Sequence[tuple[str, str]], chance: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The best way to cut every pair into chunks.

    Returns one row of chunk codes per pair, filled up with -1 on the right, and the log
    probability per letter, which is minus infinity for a pair that cannot be cut.
    """
    width = max((len(roman) for roman, _ in pairs), default=0)
    chunks = np.full((len(pairs), width), -1, dtype=np.int32)
    fit = np.full(len(pairs), -np.inf)
    lengths = np.array(SHAPES)
    for group in _groups(pairs):
        count, m, n = len(group.rows), group.roman.shape[1], group.urdu.shape[1]
        best = np.zeros((m + 1, n + 1, count))
        shape_at = np.zeros((m + 1, n + 1, count), dtype=np.int8)
        code_at = np.zeros((m + 1, n + 1, count), dtype=np.int32)
        best[0, 0] = 1
        for i, j, shape, x, y in _steps(m, n):
            code = group.code(i, j, shape)
            score = best[x, y] * chance[code]
            better = score > best[i, j]
            best[i, j][better] = score[better]
            shape_at[i, j][better] = shape
            code_at[i, j][better] = code[better]
        good = best[m, n] > 0
        with np.errstate(divide="ignore"):
            fit[group.rows] = np.log(best[m, n]) / (m + n)
        i, j = np.where(good, m, 0), np.where(good, n, 0)
        every = np.arange(count)
        backwards = []
        while (open_ := i > 0).any():
            backwards.append(np.where(open_, code_at[i, j, every], -1))
            step = lengths[shape_at[i, j, every]]
            i, j = np.where(open_, i - step[:, 0], i), np.where(open_, j - step[:, 1], j)
        if backwards:
            # Read from the end, so turn the rows round and move the filling to the right.
            rows = np.stack(backwards[::-1], axis=1)
            order = np.argsort(rows < 0, axis=1, kind="stable")
            chunks[group.rows, : rows.shape[1]] = np.take_along_axis(rows, order, axis=1)
    return chunks, fit
