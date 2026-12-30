"""Pick every setting on validation words and development sentences, never on test data."""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from romanurdu import align, data
from romanurdu import evaluate as ev
from romanurdu.model import Settings, Transliterator
from romanurdu.reader import CANDIDATES, Reader
from romanurdu.search import Index
from romanurdu.train import select

LETTERS = [
    {},
    {"order": 4},
    {"order": 6},
    {"discount": 0.9},
    {"mined_weight": 1.0},
    {"mined_share": 0.0},
]
LETTERS_SHOWN = ("order", "discount", "mined_share", "mined_weight")
LIST_WEIGHTS = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2)
UNLISTED = (0.05, 0.3, 1.0)
SENTENCES = 1500
SHARPNESS = (0.6, 0.7, 0.8, 0.9, 1.0, 1.2)
LIMITS = [round(0.05 * step, 2) for step in range(1, 20)]


def _sample(rows: Sequence, count: int) -> list:
    rows = list(rows)
    random.Random(0).shuffle(rows)
    return rows[:count]


def typed_words(folder: Path, count: int = 2500) -> list[data.Pair]:
    """Validation pairs typed by people. The mined ones are easier and less like messages."""
    pairs = [pair for pair in data.load_pairs(folder, "valid") if pair.source == "Dakshina"]
    return _sample(pairs, count)


def tune_letters(folder: Path) -> list[dict]:
    """Change one setting of the chunk model at a time."""
    words = typed_words(folder)
    truth = [pair.urdu for pair in words]
    base = Settings()
    pairs, weight = select(data.load_pairs(folder, "train"), replace(base, mined_weight=0.5))
    typed = weight >= 1
    chance = align.learn([pair for pair, own in zip(pairs, typed, strict=True) if own])
    chunks, _ = align.split(pairs, chance)
    tried = []
    for change in LETTERS:
        settings = replace(base, **change)
        rows = np.flatnonzero((chunks[:, 0] >= 0) & (typed | (settings.mined_share > 0)))
        own = np.where(typed[rows], 1, settings.mined_weight)
        model = Transliterator.count(chunks[rows], own, settings)
        guesses = model.read([pair.roman for pair in words])
        shown = {key: asdict(settings)[key] for key in LETTERS_SHOWN}
        tried.append(shown | ev.word_scores(truth, guesses))
    return tried


def tune_list(folder: Path, reader: Reader) -> list[dict]:
    """How much the word list counts, by word error rate on development sentences.

    Then how sure to sound: the smallest gap between the chance it gives and how often it is right.
    """
    words = typed_words(folder)
    truth = [pair.urdu for pair in words]
    sentences = data.load_sentences(folder, "dev")[:SENTENCES]
    distinct = sorted({*ev.roman_words(sentences), *(pair.roman for pair in words)})
    raw = dict(zip(distinct, reader.model.read(distinct, CANDIDATES), strict=True))

    def trial(**change: float) -> tuple[dict, dict]:
        """The settings with their word error rate and gap, and the ranked readings."""
        settings = replace(reader.settings, **change)
        rank = Reader(reader.model, reader.counts, settings).rank
        ranked = {word: rank(guesses) for word, guesses in raw.items()}
        scores = ev.evaluate_sentences(
            sentences,
            {"reader": ranked},
            set(reader.counts),
        )["systems"]["reader"]
        found = {
            "word_error_rate": scores["word_error_rate"],
            "gap": scores.get("confidence", {}).get("gap"),
        }
        return change | found, ranked

    tried = []
    for unlisted in UNLISTED:
        for weight in LIST_WEIGHTS:
            row, ranked = trial(unlisted=unlisted, list_weight=weight, sharpness=1.0)
            top1 = ev.word_scores(truth, [ranked[pair.roman] for pair in words])["top1"]
            tried.append(row | {"validation_words_top1": top1})
    best = min(tried, key=lambda row: row["word_error_rate"])
    chosen = {"unlisted": best["unlisted"], "list_weight": best["list_weight"]}
    return tried + [trial(**chosen, sharpness=value)[0] for value in SHARPNESS]


def tune_search(folder: Path, reader: Reader) -> list[dict]:
    """The limits for sound and for spelling with the best balance on validation words."""
    pile = ev.Pile(data.load_pairs(folder, "valid"))
    queries = _sample([word for word in pile.roman if pile.other_spellings(word)], 2000)
    wanted = [pile.other_spellings(query) for query in queries]
    index = Index(reader.model, [(word, False) for word in pile.roman])
    methods = {
        "sound": ev.by_sound(index, queries),
        "edit distance": ev.by_edits(pile.roman, queries),
    }
    return [
        {"method": name, "limit": limit, **ev.search_scores(wanted, ev.at_least(found, limit))}
        for name, found in methods.items()
        for limit in LIMITS
    ]
