import numpy as np
import pytest

from romanurdu.clean import words
from romanurdu.model import Guess, Settings
from romanurdu.reader import Reader


@pytest.fixture(scope="module")
def reader(model):
    counts = {"خبر": 50, "کتاب": 40, "دن": 30}
    return Reader(model, counts, Settings(list_weight=0.5), ["train"])


def test_a_common_word_moves_up(reader):
    guesses = [Guess("کھبر", 0.5), Guess("خبر", 0.4)]
    assert reader.rank(guesses)[0].urdu == "خبر"
    assert reader.rank(guesses, list_weight=0)[0].urdu == "کھبر"
    assert np.isclose(sum(guess.chance for guess in reader.rank(guesses)), 1)


def test_message_keeps_numbers_links_and_urdu(reader):
    out = reader.read_message("Kitab 2,500 ki hai? خبر: https://example.com/kitab?a=1 din.")
    assert out.startswith("کتاب 2,500 ")
    assert "؟ خبر: https://example.com/kitab?a=1 دن۔" in out


def test_units_and_amounts_are_not_read_as_words(reader):
    kept = "5kg 3rd 10PM 2.5km Rs.500 rs 2,500 Rs. 40 40 Rs."
    assert reader.read_message(kept) == kept
    out = reader.read_message("5kg, 2 din. Rs. 40, 3 kitab")
    assert out == "5kg، 2 دن۔ Rs. 40، 3 کتاب"
    assert reader.read_message("kitab1din") == "کتاب1دن"


@pytest.mark.parametrize(
    "kept",
    [
        "5 pm",
        "10 AM",
        "2.5 kg",
        "B-12",
        "14-B",
        "G-9/1",
        "COVID-19",
        "H7N3",
        "b4",
        "PKR 500",
        "Rs1,500",
    ],
)
def test_units_after_a_space_and_codes_are_not_read_as_words(reader, kept):
    assert reader.read_message(f"din {kept} kitab") == f"دن {kept} کتاب"


def test_a_word_next_to_a_number_is_still_read(reader):
    assert reader.read_message("2 din-raat 3 raat-5 din") == "2 دن-رات 3 رات-5 دن"


@pytest.mark.parametrize(
    ("typed", "urdu"),
    [
        ("Assalam o alaikum", "السلام علیکم"),
        ("asalam-o-alikum", "السلام علیکم"),
        ("assalamualaikum", "السلام علیکم"),
        ("As-salamu alaykum", "السلام علیکم"),
        ("Aslam u Alaikum", "السلام علیکم"),
        ("walaikum salam", "وعلیکم السلام"),
        ("Wa alaikum assalam", "وعلیکم السلام"),
        ("inshallah", "ان شاء اللہ"),
        ("In sha Allah", "ان شاء اللہ"),
        ("wa rahmatullahi", "ورحمۃ اللہ"),
        ("wa barkatuh", "وبرکاتہ"),
        ("Masha Allah", "ماشاء اللہ"),
        ("jazakallah", "جزاک اللہ"),
        ("alhamdulillah", "الحمد للہ"),
        ("bismillah", "بسم اللہ"),
    ],
)
def test_greetings_and_set_phrases_are_written_as_they_should_be(reader, typed, urdu):
    assert reader.read_message(f"{typed}, kitab. Din") == f"{urdu}، کتاب۔ دن"
    (phrase, _, _) = words(f"{typed}, kitab. Din")
    assert (phrase.text, phrase.written) == (typed, urdu)


def test_a_name_or_a_bare_greeting_is_not_a_set_phrase(reader):
    assert not any(t.written for t in words("salam Aslam bhai, kalam insan Abdullah mashal lena"))
    assert reader.read_message("salam, kitab") == "سلام، کتاب"


@pytest.mark.parametrize(
    ("typed", "urdu"),
    [
        ("SMS", "ایس ایم ایس"),
        ("CNIC", "سی این آئی سی"),
        ("PTCL", "پی ٹی سی ایل"),
        ("ATM", "اے ٹی ایم"),
        ("TV", "ٹی وی"),
        ("sms", "ایس ایم ایس"),
    ],
)
def test_abbreviations_are_written_by_the_names_of_their_letters(reader, typed, urdu):
    assert reader.read_message(f"mera {typed}, kitab") == (
        reader.read_message(f"mera {urdu}, kitab")
    )
    assert urdu in reader.read_message(f"mera {typed}, kitab")


def test_other_words_in_capitals_are_read(reader):
    assert reader.read_message("DIN ko") == reader.read_message("din ko")
    assert reader.read_message("KTB DIN") == reader.read_message("ktb din")  # all in capitals


def test_a_chat_word_without_its_vowels_is_no_abbreviation():
    said = words("yeh BHT zyada hai, SB log KB se GHR par hain, CNIC aur KBC bhi")
    assert [token.text for token in said if token.written] == ["CNIC", "KBC"]


def test_saved_reader_gives_the_same_answers(reader, tmp_path):
    path = tmp_path / "models" / "small.npz"
    reader.save(path)
    again = Reader.load(path)
    assert again.learned_from == ("train",)
    assert again.settings == reader.settings
    assert again.read(["kitab", "mohabat"]) == reader.read(["kitab", "mohabat"])


def test_a_model_keeps_the_name_it_was_given(reader, tmp_path):
    path = tmp_path / "small"
    reader.save(path)
    assert [file.name for file in tmp_path.iterdir()] == ["small"]
    assert Reader.load(path).read(["kitab"]) == reader.read(["kitab"])


def test_empty_and_unreadable_words_have_no_guess(reader):
    assert reader.read(["", "123"]) == [[], []]
    assert reader.read_message("") == ""
