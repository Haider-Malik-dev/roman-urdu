"""Edit distance from one word to a whole list at once."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


class WordTable:
    """Words as rows of letter codes, sorted by length."""

    def __init__(self, words: Sequence[str]) -> None:
        self.lengths = np.array([len(word) for word in words], dtype=np.int64)
        self.width = int(self.lengths.max(initial=0))
        self.letters = np.zeros((self.width, len(words)), dtype=np.uint16)
        for row, word in enumerate(words):
            self.letters[: len(word), row] = [ord(letter) for letter in word]

    def distances(self, word: str, rows: np.ndarray | None = None) -> np.ndarray:
        """Insertions, deletions and substitutions between `word` and each row."""
        letters = self.letters if rows is None else self.letters[:, rows]
        lengths = self.lengths if rows is None else self.lengths[rows]
        width = int(lengths.max(initial=0))
        count = letters.shape[1]
        # One line per letter of the table's words, so the answer for a short word is on its line.
        line = np.tile(np.arange(len(word) + 1, dtype=np.int16)[:, None], (1, count))
        answer = line[-1].copy()
        for i in range(width):
            diagonal = line[0].copy()
            line[0] += 1
            for j, letter in enumerate(word, 1):
                change = diagonal + (letters[i] != ord(letter))
                diagonal = line[j].copy()
                line[j] = np.minimum(np.minimum(line[j], line[j - 1]) + 1, change)
            ends = lengths == i + 1
            answer[ends] = line[-1][ends]
        return answer


def distance(left: Sequence, right: Sequence) -> int:
    """Edit distance between two sequences: letters of a word, or words of a sentence."""
    line = list(range(len(right) + 1))
    for i, a in enumerate(left, 1):
        diagonal, line[0] = line[0], i
        for j, b in enumerate(right, 1):
            diagonal, line[j] = (
                line[j],
                min(line[j] + 1, line[j - 1] + 1, diagonal + (a != b)),
            )
    return line[-1]
