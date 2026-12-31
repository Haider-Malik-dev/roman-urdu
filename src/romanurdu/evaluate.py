"""Score the reader and the search on words and sentences that were kept out of training."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from itertools import pairwise

import numpy as np

from romanurdu import clean
from romanurdu.data import Pair, urdu_words
from romanurdu.distance import WordTable, distance
from romanurdu.model import Guess
from romanurdu.search import SOUND_ALIKE, Index

SURE = 0.8
VOWELS = "اآوؤیےئء"
_NO_VOWELS = str.maketrans("", "", VOWELS)
_CONSONANTS_ALIKE = {k: v for k, v in SOUND_ALIKE.items() if chr(k) not in VOWELS}
_HARD_AND_SOFT = str.maketrans("ٹڈڑ", "تدر")

Readings = list[list[Guess]]


def overlap(train: Sequence[Pair], test: Sequence[Pair], shared_as_written: int) -> dict:
    """How much of the test set the model could have met in training."""
    words = {pair.urdu for pair in train}
    spellings = {pair.roman for pair in train}
    return {
        "test_rows": len(test),
        "test_words": len({pair.urdu for pair in test}),
        "words_shared_as_written": shared_as_written,
        "words_shared_after_cleaning": len({pair.urdu for pair in test} & words),
        "rows_with_a_training_word": sum(pair.urdu in words for pair in test),
        "rows_with_a_training_spelling_of_another_word": sum(
            pair.roman in spellings and pair.urdu not in words for pair in test
        ),
    }


def word_scores(truth: Sequence[str], guesses: Readings) -> dict:
    """Share of words that are right, first or among five, and wrong letters per letter."""
    pairs = list(zip(truth, guesses, strict=True))
    first = [(word, found[0].urdu if found else "") for word, found in pairs]
    return {
        "words": len(truth),
        "top1": float(np.mean([word == guess for word, guess in first])),
        "top5": float(np.mean([word in [g.urdu for g in found[:5]] for word, found in pairs])),
        "letter_error_rate": sum(distance(guess, word) for word, guess in first)
        / sum(len(word) for word in truth),
    }


def error_kind(guess: str, truth: str) -> str:
    """What went wrong, from the smallest slip to the largest."""

    def same(*foldings: dict) -> bool:
        left, right = guess, truth
        for folding in foldings:
            left, right = left.translate(folding), right.translate(folding)
        return left == right

    if same(_CONSONANTS_ALIKE):
        return "another letter with the same sound"
    if guess[:-1] == truth[:-1] and {guess[-1:], truth[-1:]} == {"ا", "ہ"}:
        return "final a written with the other letter"
    if guess.removesuffix("ں") == truth.removesuffix("ں"):
        return "final nasal n left out or added"
    if same(_HARD_AND_SOFT):
        return "hard or soft t, d or r"
    if same(_NO_VOWELS):
        gap = len(guess) - len(truth)
        if gap < 0:
            return "vowel letter left out"
        return "vowel letter added" if gap > 0 else "another vowel letter"
    if same(_CONSONANTS_ALIKE, _HARD_AND_SOFT, _NO_VOWELS):
        return "more than one of these"
    return "another consonant"


def errors(truth: Sequence[str], guesses: Readings) -> dict[str, float]:
    kinds = Counter(
        error_kind(found[0].urdu if found else "", word)
        for word, found in zip(truth, guesses, strict=True)
        if not found or found[0].urdu != word
    )
    return {kind: count / kinds.total() for kind, count in kinds.most_common()}


def has_chances(guesses: Readings) -> bool:
    """The simple systems give one answer and always say 100%."""
    return any(found and found[0].chance < 1 for found in guesses)


def as_written(rows: Sequence[Pair], found: Mapping[str, list[Guess]]) -> dict[str, float]:
    """First answers against the untouched file, by source.

    Here an Arabic form of a letter or a vowel mark in the test word counts as an error.
    """
    right: dict[str, list[bool]] = {}
    for row in rows:
        guesses = found.get(clean.roman(row.roman))
        right.setdefault(row.source, []).append(bool(guesses) and guesses[0].urdu == row.urdu)
    return {source: float(np.mean(hits)) for source, hits in sorted(right.items())}


def confidence(truth: Sequence[str], guesses: Readings) -> dict:
    """Is a word that gets 80% right eight times out of ten?"""
    chance = np.array([found[0].chance if found else 0.0 for found in guesses])
    right = np.array([bool(f) and f[0].urdu == w for w, f in zip(truth, guesses, strict=True)])
    edges = [0, 0.2, 0.4, 0.6, 0.8, 1.0]
    bands = []
    for low, high in pairwise(edges):
        inside = (chance >= low) & ((chance < high) | (high == 1))
        if inside.any():
            bands.append(
                {
                    "from": low,
                    "to": high,
                    "share": float(inside.mean()),
                    "says": float(chance[inside].mean()),
                    "is_right": float(right[inside].mean()),
                }
            )
    sure = chance >= SURE
    return {
        "bands": bands,
        "gap": float(sum(b["share"] * abs(b["says"] - b["is_right"]) for b in bands)),
        "sure": {
            "at_least": SURE,
            "share": float(sure.mean()),
            "is_right": float(right[sure].mean()) if sure.any() else None,
            "the_rest_is_right": float(right[~sure].mean()) if (~sure).any() else None,
        },
    }


def evaluate_words(
    train: Sequence[Pair], test: Sequence[Pair], systems: Mapping[str, Readings], main: str
) -> dict:
    """The same test rows twice: all of them, and only those with a word never seen."""
    known = {pair.urdu for pair in train}
    new = [row for row, pair in enumerate(test) if pair.urdu not in known]
    # Mined pairs are often two words stuck together, so a test word can hide in a longer one.
    everything = "|".join(sorted(known))
    hidden = {word for word in {test[row].urdu for row in new} if word in everything}

    def part(rows: Sequence[int], name: str) -> tuple[list[str], Readings]:
        return [test[row].urdu for row in rows], [systems[name][row] for row in rows]

    def scores(rows: Sequence[int]) -> dict:
        return {name: word_scores(*part(rows, name)) for name in systems}

    truth, guesses = part(new, main)
    return {
        "all_words": scores(range(len(test))),
        "new_words": scores(new),
        "new_words_not_inside_a_training_word": scores(
            [row for row in new if test[row].urdu not in hidden]
        ),
        "by_source": {
            source: scores([row for row in new if test[row].source == source])
            for source in sorted({test[row].source for row in new})
        },
        "confidence": {
            name: confidence(*part(new, name)) for name in systems if has_chances(systems[name])
        },
        "errors": errors(truth, guesses),
    }


def roman_words(sentences: Sequence[tuple[str, str]]) -> list[str]:
    """Every different Roman word, for reading all of them at once."""
    return sorted(
        {token.word for text, _ in sentences for token in clean.tokens(text) if not token.is_urdu}
    )


def one_by_one(
    sentences: Sequence[tuple[str, str]], found: Mapping[str, list[Guess]]
) -> list[Readings]:
    """Readings of the words of every sentence, for a system that reads each word on its own.

    A word that is in Urdu script already stays as it is.
    """
    return [
        [
            [Guess(token.word, 1.0)] if token.is_urdu else found[token.word]
            for token in clean.tokens(text)
        ]
        for text, _ in sentences
    ]


def evaluate_sentences(
    sentences: Sequence[tuple[str, str]],
    systems: Mapping[str, Sequence[Readings]],
    known: set[str],
    repeated: Sequence[bool] | None = None,
) -> dict:
    """Word error rate over whole sentences, from the readings of every word in each of them.

    Where both scripts have the same number of words they are also compared one by one, which
    shows how known and new words do and whether the confidence can be trusted. `repeated` marks
    sentences that also occur in the text behind the word list. They are counted once more without.
    """
    roman = [[token.word for token in clean.tokens(text)] for text, _ in sentences]
    truth = [urdu_words(native) for _, native in sentences]
    rows = [row for row, words in enumerate(truth) if words and roman[row]]
    total = sum(len(truth[row]) for row in rows)
    level = [row for row in rows if len(truth[row]) == len(roman[row])]
    wanted = [word for row in level for word in truth[row]]
    new = np.array([word not in known for word in wanted])
    report: dict = {
        "sentences": len(rows),
        "words": total,
        "sentences_with_equal_word_count": len(level),
        "words_compared_one_by_one": len(wanted),
        "new_word_share": float(new.mean()),
        "systems": {},
    }
    fresh = [row for row in rows if not repeated[row]] if repeated else rows
    if repeated:
        report["sentences_in_the_word_list_text"] = len(rows) - len(fresh)
    for name, found in systems.items():
        wrong = {
            row: distance([g[0].urdu if g else "" for g in found[row]], truth[row]) for row in rows
        }
        guesses = [guesses for row in level for guesses in found[row]]
        right = np.array([bool(g) and g[0].urdu == w for g, w in zip(guesses, wanted, strict=True)])
        report["systems"][name] = {
            "word_error_rate": sum(wrong.values()) / total,
            "words_right": float(right.mean()),
            "known_words_right": float(right[~new].mean()),
            "new_words_right": float(right[new].mean()) if new.any() else None,
        }
        if repeated:
            words = sum(len(truth[row]) for row in fresh)
            rate = sum(wrong[row] for row in fresh) / words if words else None
            report["systems"][name]["word_error_rate_without_those"] = rate
        if has_chances(guesses):
            report["systems"][name]["confidence"] = confidence(wanted, guesses)
    return report


class Pile:
    """Test words as a pile to search in. A find is right if it writes the same Urdu word."""

    def __init__(self, pairs: Sequence[Pair]) -> None:
        self.meanings: dict[str, set[str]] = {}
        self.spellings: dict[str, set[str]] = {}
        for pair in pairs:
            self.meanings.setdefault(pair.roman, set()).add(pair.urdu)
            self.spellings.setdefault(pair.urdu, set()).add(pair.roman)
        self.roman = sorted(self.meanings)
        self.urdu = sorted(self.spellings)

    def other_spellings(self, roman: str) -> set[str]:
        same = set().union(*(self.spellings[urdu] for urdu in self.meanings[roman]))
        return same - {roman}


def search_scores(wanted: Sequence[set[str]], found: Sequence[set[str]]) -> dict:
    """Averages over queries, so a word with many spellings does not count more."""
    hits = [len(w & f) for w, f in zip(wanted, found, strict=True)]
    returned = sum(len(f) for f in found)
    recall = float(np.mean([h / len(w) for h, w in zip(hits, wanted, strict=True)]))
    precision = sum(hits) / returned if returned else 0.0
    return {
        "queries": len(wanted),
        "found": recall,
        "wrong_per_query": (returned - sum(hits)) / len(wanted),
        "right_among_returned": precision if returned else None,
        "f1": 2 * recall * precision / (recall + precision) if recall + precision else 0.0,
    }


Close = list[dict[str, float]]  # for every query, how close each found word is, from 0 to 1


def by_sound(index: Index, queries: Sequence[str], is_urdu: bool = False) -> Close:
    asked = [(query, is_urdu) for query in queries]
    return [
        {word: score for (word, _), score in found.items() if word != query}
        for query, found in zip(queries, index.find(asked, 0.01), strict=True)
    ]


def by_edits(pile: Sequence[str], queries: Sequence[str]) -> Close:
    """One minus the edit distance as a share of the longer word."""
    table = WordTable(pile)
    found = []
    for query in queries:
        rows = np.flatnonzero(np.abs(table.lengths - len(query)) <= len(query) // 2)
        longer = np.maximum(table.lengths[rows], len(query))
        close = 1 - table.distances(query, rows) / longer
        keep = close >= 0.5
        found.append(
            {
                pile[row]: score
                for row, score in zip(rows[keep].tolist(), close[keep].tolist(), strict=True)
                if pile[row] != query
            }
        )
    return found


def at_least(found: Close, limit: float) -> list[set[str]]:
    return [{word for word, score in words.items() if score >= limit} for words in found]
