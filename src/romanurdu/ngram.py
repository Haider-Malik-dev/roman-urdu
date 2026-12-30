"""A smoothed n-gram model over chunks, stored in flat arrays so many words score at once."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

START, END = 0, 1  # chunk numbers 0 and 1 mark the edges of a word
ROOT = 0  # the state that remembers nothing


@dataclass
class Ngrams:
    """An automaton. A state is a remembered history, an arc is a chunk that followed it."""

    size: int  # number of chunks, START and END included
    keys: np.ndarray  # state * size + chunk, sorted
    logp: np.ndarray
    target: np.ndarray  # the state after the arc
    shorter: np.ndarray  # per state, the same history without its oldest chunk
    leave: np.ndarray  # per state, the log weight of falling back to the shorter history

    @property
    def start(self) -> int:
        return 1 + START

    def step(self, state: np.ndarray, chunk: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Log probability of each chunk after each state, and the states that follow."""
        logp = np.zeros(len(state))
        target = np.zeros(len(state), dtype=np.int64)
        waiting = np.arange(len(state))
        state = state.copy()
        while len(waiting):
            key = state * self.size + chunk[waiting]
            at = np.minimum(np.searchsorted(self.keys, key), len(self.keys) - 1)
            hit = self.keys[at] == key
            done = waiting[hit]
            logp[done] += self.logp[at[hit]]
            target[done] = self.target[at[hit]]
            waiting, state = waiting[~hit], state[~hit]
            logp[waiting] += self.leave[state]
            state = self.shorter[state]
        return logp, target


def _discounted(count: np.ndarray, discount: float) -> np.ndarray:
    return count - discount * np.minimum(count, 1)


def fit(
    chunks: np.ndarray,
    weight: np.ndarray,
    size: int,
    order: int = 5,
    discount: float = 0.75,
    keep: float = 0.0,
) -> Ngrams:
    """Kneser-Ney smoothing with one discount.

    `chunks` has one word per row, filled up with -1. `weight` says how much a word counts.
    Histories of two or more chunks seen no more than `keep` times are dropped to save space.
    """
    words = len(chunks)
    length = (chunks >= 0).sum(axis=1)
    total = int(length.sum()) + 2 * words
    first = np.concatenate([[0], np.cumsum(length + 2)[:-1]])
    token = np.empty(total, dtype=np.int64)
    inside = np.ones(total, dtype=bool)
    inside[first] = inside[first + length + 1] = False
    token[first], token[first + length + 1] = START, END
    token[inside] = chunks[chunks >= 0]
    place = np.arange(total) - np.repeat(first, length + 2)
    mass = np.repeat(weight.astype(float), length + 2)

    # Number every history. State 1 + g is the history that holds only chunk g.
    state = 1 + token
    grams: list[dict[str, np.ndarray]] = []
    states = 1 + size
    for k in range(2, order + 1):
        at = np.flatnonzero(place >= k - 1)
        at = at[state[at - 1] > 0]
        key, one, inverse = np.unique(
            state[at - 1] * size + token[at], return_index=True, return_inverse=True
        )
        count = np.bincount(inverse, mass[at])
        starts = place[at[one]] == k - 1
        gram = {
            "context": key // size,
            "chunk": key % size,
            "suffix": state[at[one]],
            "count": count,
            "starts": starts,
        }
        kept = np.flatnonzero((count > keep) if k > 2 else count > 0)
        number = np.zeros(len(key), dtype=np.int64)
        number[kept] = states + np.arange(len(kept))
        gram["kept"], gram["number"] = kept, number
        grams.append(gram)
        after = np.zeros(total, dtype=np.int64)
        after[at] = number[inverse]
        if k < order:
            states += len(kept)
        state = after
    shorter = np.zeros(states, dtype=np.int64)
    leave = np.zeros(states)

    # Below the top order, count how many different chunks came before, not how often.
    def left_neighbours(k: int, slots: int) -> np.ndarray:
        longer = grams[k - 1]
        return np.bincount(longer["suffix"], np.minimum(longer["count"], 1), minlength=slots)

    single = left_neighbours(1, 1 + size)[1:] if order > 1 else np.bincount(token, mass, size)
    single[START] = 0
    even = 1 / (size - 1)
    reduced = _discounted(single, discount)
    p = np.zeros(states)
    p[1 : 1 + size] = (reduced + (single.sum() - reduced.sum()) * even) / single.sum()
    p[1 + START] = np.finfo(float).tiny
    keys = [np.arange(size, dtype=np.int64)]
    logps = [np.log(p[1 : 1 + size])]
    targets = [np.arange(1, 1 + size, dtype=np.int64)]

    for k in range(2, order + 1):
        gram = grams[k - 2]
        count = gram["count"]
        if k < order:
            kinds = left_neighbours(k, states)
            # Nothing can come before the start of a word, so those keep their real count.
            count = np.where(gram["starts"], count, kinds[gram["number"]])
            count = np.where(gram["number"] > 0, count, np.minimum(gram["count"], 1))
        context, kept = gram["context"], gram["kept"]
        everything = np.bincount(context, count, minlength=states)
        everything[everything == 0] = 1
        reduced = _discounted(count, discount)[kept]
        context = context[kept]
        share = 1 - np.bincount(context, reduced, minlength=states) / everything
        used = np.unique(context)
        leave[used] = np.log(np.maximum(share[used], 1e-12))
        value = reduced / everything[context] + share[context] * p[gram["suffix"][kept]]
        keys.append(context * size + gram["chunk"][kept])
        logps.append(np.log(value))
        if k < order:
            number = gram["number"][kept]
            p[number] = value
            shorter[number] = gram["suffix"][kept]
            targets.append(number)
        else:
            targets.append(gram["suffix"][kept])
    key = np.concatenate(keys)
    by = np.argsort(key)
    return Ngrams(
        size=size,
        keys=key[by],
        logp=np.concatenate(logps)[by].astype(np.float32),
        target=np.concatenate(targets)[by].astype(np.int32),
        shorter=shorter.astype(np.int32),
        leave=leave.astype(np.float32),
    )
