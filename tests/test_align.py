import numpy as np

from romanurdu import align


def cut(pair, chance):
    chunks, fit = align.split([pair], chance)
    return [align.decode(int(code)) for code in chunks[0] if code >= 0], fit[0]


def test_chunk_codes_read_back():
    group = next(align._groups([("chh", "چھ")]))
    read = [align.decode(int(group.code(3, 2, shape)[0])) for shape in range(len(align.SHAPES))]
    assert read == [("h", ""), ("h", "ھ"), ("hh", "ھ"), ("chh", "ھ"), ("h", "چھ")]


def test_two_letters_for_one_sound_are_learned(pairs):
    chance = align.learn(pairs)
    chunks, _ = cut(("shaam", "شام"), chance)
    assert ("sh", "ش") in chunks
    assert "".join(roman for roman, _ in chunks) == "shaam"
    assert "".join(urdu for _, urdu in chunks) == "شام"


def test_probabilities_add_up(pairs):
    assert np.isclose(align.learn(pairs, rounds=2).sum(), 1)


def test_a_pair_that_cannot_be_cut_is_marked(pairs):
    chance = align.learn(pairs)
    # Six Urdu letters cannot come from two Roman ones, because a chunk writes at most two.
    chunks, fit = cut(("ab", "پاکستان"), chance)
    assert chunks == []
    assert fit == -np.inf
