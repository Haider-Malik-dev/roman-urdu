import pytest

from romanurdu.search import Index, sound

WORDS = [("khabar", False), ("khaber", False), ("khana", False), ("خبر", True), ("کھانا", True)]


@pytest.fixture(scope="module")
def index(model):
    return Index(model, WORDS)


def test_letters_that_sound_alike_are_one():
    assert sound("ذہن") == sound("زحن")
    assert sound("طالب") == sound("تالب")


def test_roman_query_finds_other_spelling_and_urdu(index):
    found = index.find([("khabar", False)], similar=0.1)[0]
    assert ("khaber", False) in found
    assert ("خبر", True) in found
    assert ("khana", False) not in found


def test_urdu_query_finds_roman(index):
    found = index.find([("خبر", True)], similar=0.1)[0]
    assert ("khabar", False) in found
    assert ("کھانا", True) not in found


def test_a_word_finds_itself_first_and_scores_stay_below_one(index):
    found = index.find([("khana", False)], similar=0.0)[0]
    assert next(iter(found.items())) == (("khana", False), 1.0)
    assert all(0 <= score <= 1 + 1e-9 for score in found.values())
