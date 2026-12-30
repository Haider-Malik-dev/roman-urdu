import numpy as np

from romanurdu.model import Settings, Transliterator


def test_known_spelling_is_read(model):
    best = model.read(["zindagi"])[0][0]
    assert best.urdu == "زندگی"
    assert 0 < best.chance <= 1


def test_new_spelling_of_a_known_word_is_read(model):
    first = [guess.urdu for guess in model.read(["shukriyaa"])[0]]
    assert "شکریہ" in first[:5]


def test_guesses_are_different_and_ranked(model):
    guesses = model.read(["khabar"], most=8)[0]
    assert len({guess.urdu for guess in guesses}) == len(guesses) == 8
    chances = [guess.chance for guess in guesses]
    assert chances == sorted(chances, reverse=True)
    assert sum(chances) <= 1 + 1e-9


def test_a_batch_gives_the_same_answers_as_single_words(model):
    words = ["dost", "", "zameen", "xq", "darwaza"]
    together = model.read(words)
    assert together[1] == []
    for word, guesses in zip(words, together, strict=True):
        alone = model.read([word])[0]
        assert [g.urdu for g in alone[:3]] == [g.urdu for g in guesses[:3]]
        assert np.allclose([g.chance for g in alone], [g.chance for g in guesses])


def test_mined_pairs_count_less():
    pairs = [("sana", "ثنا")] * 2 + [("sana", "سنا")] * 3
    trust_first = Transliterator.train(pairs, np.array([1, 1, 0.1, 0.1, 0.1]), Settings(order=3))
    assert trust_first.read(["sana"])[0][0].urdu == "ثنا"
    trust_all = Transliterator.train(pairs, np.ones(5), Settings(order=3))
    assert trust_all.read(["sana"])[0][0].urdu == "سنا"
