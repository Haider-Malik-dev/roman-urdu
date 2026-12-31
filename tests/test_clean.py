from romanurdu.clean import roman, tokens, urdu


def test_arabic_letters_become_urdu_ones():
    # The same word typed on an Arabic keyboard: other codes for ye, kaf and he.
    assert urdu("كتابي") == urdu("کتابی") == "کتابی"
    assert urdu("شكريه") == "شکریہ"


def test_vowel_marks_and_invisible_characters_are_dropped():
    assert urdu("مُحَمَّد") == "محمد"
    assert urdu("کر\u200cتا") == "کرتا"


def test_alef_with_a_separate_madda_is_one_letter():
    assert urdu("ا\u0653ج") == urdu("آج") == "آج"


def test_roman_keeps_letters_and_shortens_stretched_ones():
    assert roman("Ma'loom") == "maloom"
    assert roman("bohaaaaat") == roman("bohaat") == "bohaat"
    assert roman("café") == "cafe"


def test_a_word_in_the_other_script_is_empty():
    assert urdu("zindagi 24") == ""
    assert roman("زندگی") == ""


def test_tokens_skip_links_and_numbers_and_keep_places():
    message = "Kal 5 baje www.example.com/khabar par خبر, ali@example.com"
    found = list(tokens(message))
    assert [t.word for t in found] == ["kal", "baje", "par", "خبر"]
    assert [t.is_urdu for t in found] == [False, False, False, True]
    assert all(message[t.start : t.start + len(t.text)] == t.text for t in found)


def test_a_word_with_short_vowels_stays_one_word():
    found = [(token.text, token.word) for token in tokens("اُس نے دُکان، café")]
    assert found == [("اُس", "اس"), ("نے", "نے"), ("دُکان", "دکان"), ("café", "cafe")]
    assert [token.word for token in tokens("cafe\u0301s")] == ["cafes"]
