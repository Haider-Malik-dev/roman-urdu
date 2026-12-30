from romanurdu.clean import roman, urdu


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
