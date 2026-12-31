"""Put a reader together from the downloaded files."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from romanurdu import data
from romanurdu.context import Neighbours
from romanurdu.model import Settings, Transliterator
from romanurdu.reader import Reader

# People typed these. Nearly all other training pairs were matched by a program on web text, and
# many of those are two words stuck together.
TYPED = {"Dakshina", "AK-Uni", "AK-NEI", "AK-NEF"}
RARE = 3  # a word seen once or twice in Wikipedia is left out of the list


def select(pairs: Sequence[data.Pair], settings: Settings) -> tuple[list, np.ndarray]:
    """Every typed pair with full weight, and an even sample of the mined ones with less."""
    typed = [pair for pair in pairs if pair.source in TYPED]
    mined = [pair for pair in pairs if pair.source not in TYPED]
    every = max(1, round(1 / settings.mined_share)) if settings.mined_share else 0
    mined = mined[::every] if every else []
    weight = np.concatenate(
        [np.ones(len(typed)), np.full(len(mined), float(settings.mined_weight))]
    )
    return [(pair.roman, pair.urdu) for pair in typed + mined], weight


def word_list(folder: Path) -> dict[str, int]:
    counts = data.count_words(folder)
    return {word: count for word, count in counts.most_common() if count >= RARE}


def build(folder: Path, splits: Sequence[str], settings: Settings | None = None) -> Reader:
    settings = settings or Settings()
    every = [pair for split in splits for pair in data.load_pairs(folder, split)]
    pairs, weight = select(every, settings)
    del every
    model = Transliterator.train(pairs, weight, settings)
    del pairs
    counts = word_list(folder)
    neighbours = Neighbours.learn(counts, settings, data.wikipedia(folder))
    return Reader(model, counts, settings, splits, neighbours)
