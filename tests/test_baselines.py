import random

import numpy as np

from romanurdu.baselines import NearestSpelling, letter_table
from romanurdu.distance import WordTable, distance


def test_letter_table_leaves_short_vowels_out():
    assert letter_table("kitab") == "کتب"
    assert letter_table("kitaab") == "کتاب"
    assert letter_table("aadmi") == "آدمی"
    assert letter_table("shehar") == "شیہر"


def test_nearest_spelling_looks_up_then_falls_back_to_the_closest():
    lookup = NearestSpelling([("dost", "دوست"), ("dost", "دوست"), ("dost", "دست"), ("din", "دن")])
    assert lookup.read("dost") == "دوست"
    assert lookup.read("doost") == "دوست"
    assert lookup.read("deen") == "دن"
    assert lookup.read("xyz") == ""


def test_both_distances_agree():
    rng = random.Random(0)
    words = ["".join(rng.choices("abc", k=rng.randint(1, 7))) for _ in range(200)]
    table = WordTable(words)
    for word in words[:20]:
        assert table.distances(word).tolist() == [distance(word, other) for other in words]
    rows = np.array([3, 5, 8])
    assert table.distances("abca", rows).tolist() == [distance("abca", words[r]) for r in rows]


def test_distance_counts_words_too():
    assert distance(["us", "ne", "kaha"], ["us", "kaha", "tha"]) == 2
