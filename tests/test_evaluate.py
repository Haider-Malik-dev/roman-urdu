import json

import numpy as np

from romanurdu import evaluate as ev
from romanurdu.data import Pair
from romanurdu.model import Guess


def only(word, chance=0.9):
    return [Guess(word, chance)]


def test_word_scores_count_first_five_and_letters():
    guesses = [only("دن"), [Guess("رت", 0.6), Guess("رات", 0.3)], []]
    scores = ev.word_scores(["دن", "رات", "شب"], guesses)
    assert np.isclose(scores["top1"], 1 / 3)
    assert np.isclose(scores["top5"], 2 / 3)
    # One letter missing in "rt", both letters missing in the empty answer, of seven in total.
    assert np.isclose(scores["letter_error_rate"], 3 / 7)


def test_error_kinds():
    assert ev.error_kind("زہن", "ذہن") == "another letter with the same sound"
    assert ev.error_kind("کتہ", "کتا") == "final a written with the other letter"
    assert ev.error_kind("انسانو", "انسانوں") == "final nasal n left out or added"
    assert ev.error_kind("", "دن") == "another consonant"
    assert ev.error_kind("تماتر", "ٹماٹر") == "hard or soft t, d or r"
    assert ev.error_kind("کتب", "کتاب") == "vowel letter left out"
    assert ev.error_kind("کیتاب", "کتاب") == "vowel letter added"
    assert ev.error_kind("کتیب", "کتاب") == "another vowel letter"
    assert ev.error_kind("سبون", "صابون") == "more than one of these"
    assert ev.error_kind("بات", "رات") == "another consonant"


def test_a_word_seen_under_another_spelling_is_not_new():
    train = [Pair("kitab", "کتاب", "Dakshina"), Pair("dinraat", "دنرات", "IndicCorp")]
    test = [
        Pair("kitaab", "کتاب", "Dakshina"),
        Pair("raat", "رات", "Dakshina"),
        Pair("subah", "صبح", "AK-Uni"),
    ]
    systems = {"model": [only("کتاب"), only("رات"), only("سبح")]}
    report = json.loads(json.dumps(ev.evaluate_words(train, test, systems, "model")))
    assert report["all_words"]["model"]["words"] == 3
    assert report["new_words"]["model"]["words"] == 2
    assert report["new_words"]["model"]["top1"] == 0.5
    # "raat" is part of a longer training word, so only "subah" is left.
    assert report["new_words_not_inside_a_training_word"]["model"]["words"] == 1
    assert report["errors"] == {"another letter with the same sound": 1.0}
    shared = ev.overlap(train, test, 0)
    assert shared["words_shared_after_cleaning"] == shared["rows_with_a_training_word"] == 1


def test_as_written_does_not_forgive_an_arabic_letter():
    rows = [
        Pair("Kitaab", "كتاب", "AK-Uni"),
        Pair("din", "دن", "Dakshina"),
        Pair("1", "۱", "AK-Uni"),
    ]
    found = {"kitaab": only("کتاب"), "din": only("دن")}
    assert ev.as_written(rows, found) == {"AK-Uni": 0.0, "Dakshina": 1.0}


def test_confidence_compares_what_it_says_with_what_is_right():
    truth = ["دن"] * 10
    guesses = [only("دن", 0.9)] * 8 + [only("رات", 0.9)] * 2
    report = ev.confidence(truth, guesses)
    assert report["sure"]["share"] == 1
    assert np.isclose(report["sure"]["is_right"], 0.8)
    assert np.isclose(report["gap"], 0.1)


def test_urdu_words_in_a_roman_sentence_are_not_read():
    sentences = [("din اور raat", "دن اور رات")]
    assert ev.roman_words(sentences) == ["din", "raat"]
    table = {"din": only("دن"), "raat": only("رات")}
    assert ev.one_by_one(sentences, table) == [[only("دن"), only("اور", 1.0), only("رات")]]


def test_sentences_are_scored_by_word():
    table = {"din": only("دن"), "raat": only("رت"), "aur": only("اور")}
    sentences = [("Din aur raat", "دن اور رات۔"), ("din", "دن رات")]
    systems = {"table": ev.one_by_one(sentences, table)}
    report = ev.evaluate_sentences(sentences, systems, {"دن", "اور"}, [False, True])
    assert report["words"] == 5
    assert np.isclose(report["systems"]["table"]["word_error_rate"], 2 / 5)
    assert report["sentences_with_equal_word_count"] == 1
    assert report["systems"]["table"]["known_words_right"] == 1
    assert report["systems"]["table"]["new_words_right"] == 0
    assert report["sentences_in_the_word_list_text"] == 1
    assert np.isclose(report["systems"]["table"]["word_error_rate_without_those"], 1 / 3)


def test_pile_knows_the_other_spellings():
    pile = ev.Pile([Pair("raat", "رات", ""), Pair("rat", "رات", ""), Pair("din", "دن", "")])
    assert pile.other_spellings("raat") == {"rat"}
    assert pile.other_spellings("din") == set()


def test_a_lower_limit_finds_more_and_more_wrong_words():
    wanted = [{"rat", "raath"}, {"dinn"}]
    found = [{"rat": 0.9, "raath": 0.4, "baat": 0.5}, {"dinn": 0.8}]
    strict = ev.search_scores(wanted, ev.at_least(found, 0.8))
    assert (strict["found"], strict["wrong_per_query"]) == (0.75, 0)
    assert ev.search_scores(wanted, [set(), set()])["right_among_returned"] is None
    loose = ev.search_scores(wanted, ev.at_least(found, 0.1))
    assert (loose["found"], loose["wrong_per_query"]) == (1, 0.5)


def test_edit_search_leaves_the_query_out():
    found = ev.by_edits(["raat", "rat", "din"], ["raat"])[0]
    assert found == {"rat": 0.75}


def test_sound_search_uses_the_reader(model):
    index = ev.Index(model, [("khabar", False), ("khaber", False), ("خبر", True)])
    found = ev.by_sound(index, ["khabar"])[0]
    assert set(found) == {"khaber", "خبر"}
