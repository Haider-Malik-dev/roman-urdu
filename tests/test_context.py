from collections import Counter

import numpy as np
import pytest

from romanurdu import clean
from romanurdu.context import NUMBER, Neighbours, rows
from romanurdu.data import urdu_words
from romanurdu.model import Guess, Settings
from romanurdu.reader import Reader

TEXT = """
میرا بھائی گھر پر ہے۔ میرا بھائی کل آیا۔ میرا بھائی ٹھیک ہے
وہ بھی گھر پر ہے۔ یہ بھی ٹھیک ہے۔ وہ بھی کل آیا۔ یہ بھی گھر ہے۔ وہ بھی ہے
2 دن کی بات۔ 5 دن کی بات۔ 1,200 دن کی بات
دین کی بات۔ دین کی بات۔ دین کی بات۔ دین کی بات
""".splitlines()
COUNTS = dict(Counter(word for line in TEXT for word in urdu_words(line)))
ALSO_OR_BROTHER = [Guess("بھی", 0.7), Guess("بھائی", 0.3)]


def one(word: str) -> list[Guess]:
    return [Guess(word, 1.0)]


@pytest.fixture(scope="module")
def neighbours() -> Neighbours:
    return Neighbours.learn(COUNTS, Settings(), TEXT)


def test_the_word_before_decides(neighbours):
    assert neighbours.weigh([one("میرا"), ALSO_OR_BROTHER])[1][0].urdu == "بھائی"
    assert neighbours.weigh([one("وہ"), ALSO_OR_BROTHER])[1][0].urdu == "بھی"


def test_the_word_after_decides(neighbours):
    hers_or_mine = [Guess("وہ", 0.7), Guess("میرا", 0.3)]
    assert neighbours.weigh([hers_or_mine, one("بھائی")])[0][0].urdu == "میرا"


def test_a_number_counts_as_a_word(neighbours):
    religion_or_day = [Guess("دین", 0.6), Guess("دن", 0.4)]
    assert neighbours.weigh([one(NUMBER), religion_or_day])[1][0].urdu == "دن"
    assert neighbours.weigh([religion_or_day, one("کی")])[0][0].urdu == "دین"


def test_chances_are_those_of_adding_up_every_way_to_read_the_row(neighbours):
    readings = [
        [Guess("وہ", 0.6), Guess("میرا", 0.4)],
        ALSO_OR_BROTHER,
        [Guess("کل", 0.5), Guess("گھر", 0.3), Guess("قل", 0.2)],
    ]
    total: Counter[tuple[int, str]] = Counter()
    for a in readings[0]:
        for b in readings[1]:
            for c in readings[2]:
                steps = neighbours._step([a], [b]) + neighbours._step([b], [c])
                share = a.chance * b.chance * c.chance * np.exp(steps[0, 0])
                for place, guess in enumerate((a, b, c)):
                    total[place, guess.urdu] += share
    whole = total.total() / 3
    for place, guesses in enumerate(neighbours.weigh(readings)):
        assert sum(guess.chance for guess in guesses) == pytest.approx(1)
        for guess in guesses:
            assert guess.chance == pytest.approx(total[place, guess.urdu] / whole)


def test_a_word_alone_or_next_to_an_unknown_one_keeps_its_chances(neighbours):
    for readings in ([ALSO_OR_BROTHER], [one("قلفی"), ALSO_OR_BROTHER]):
        found = neighbours.weigh(readings)[-1]
        assert [guess.urdu for guess in found] == ["بھی", "بھائی"]
        assert [guess.chance for guess in found] == pytest.approx([0.7, 0.3])


def test_rows_end_with_the_sentence_and_know_numbers():
    message = "kal aya. 2 din, phir gaya? xx ok 3"
    words = clean.tokens(message)
    readable = [word.text != "xx" for word in words]
    assert rows(message, words, readable) == [[0, 1], [None, 2, 3, 4], [6]]


def test_a_message_is_read_as_a_whole(model):
    counts = COUNTS | {"دن": 3}
    alone = Reader(model, counts, Settings())
    together = Reader(
        model, counts, Settings(), neighbours=Neighbours.learn(counts, Settings(), TEXT)
    )
    message = "میرا bhai, وہ bhi"
    words = clean.words(message)
    first, second = (
        [guesses[0].chance for guesses in reader.read_words(message, words)][1]
        for reader in (alone, together)
    )
    assert second > first
    assert together.read(["bhai"]) == alone.read(["bhai"])
    assert together.read_message("") == ""
    assert together.read_message("123?") == "123؟"


def test_words_in_urdu_script_are_not_read_as_letters():
    class Letters:
        def read(self, words, most):
            assert words == ["din"]
            return [[Guess("دین", 0.6), Guess("دن", 0.4)]]

    reader = Reader(Letters(), COUNTS, Settings())
    message = "کل din"
    first, second = reader.read_words(message, clean.tokens(message))
    assert first == [Guess("کل", 1.0)]
    assert len(second) == 2


def test_the_pairs_are_saved(model, neighbours, tmp_path):
    reader = Reader(model, COUNTS, Settings(), neighbours=neighbours)
    reader.save(tmp_path / "reader.npz")
    again = Reader.load(tmp_path / "reader.npz").neighbours
    readings = [one("میرا"), ALSO_OR_BROTHER, one("کل")]
    assert again.weigh(readings) == neighbours.weigh(readings)
