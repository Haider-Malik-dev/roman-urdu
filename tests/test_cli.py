import json
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from romanurdu.cli import app
from romanurdu.model import Settings
from romanurdu.reader import Reader

runner = CliRunner()


@pytest.fixture(scope="module")
def saved(model, tmp_path_factory):
    path = tmp_path_factory.mktemp("models") / "reader.npz"
    Reader(model, {"کتاب": 40, "خبر": 50}, Settings(), ["train", "test"]).save(path)
    return str(path)


def test_read_writes_urdu(saved):
    result = runner.invoke(app, ["read", "Kitab 5", "--model", saved])
    assert result.exit_code == 0, result.output
    assert result.output == "کتاب 5\n"


def test_read_lists_alternatives_from_stdin(saved):
    result = runner.invoke(
        app, ["read", "-", "--top", "3", "--model", saved], input="kitab khabar\n"
    )
    first, second = result.output.splitlines()
    assert first.startswith("kitab   کتاب ")
    assert second.count("%") == 3
    assert " 0%" not in result.output
    assert " 100%" not in result.output


def test_read_json(saved):
    result = runner.invoke(app, ["read", "khabar", "--json", "--top", "2", "--model", saved])
    report = json.loads(result.output)
    assert report["words"][0]["word"] == "khabar"
    assert len(report["words"][0]["readings"]) == 2
    assert '"urdu": "خبر"' in result.output


def test_read_lists_only_the_words_it_reads(saved):
    result = runner.invoke(app, ["read", "5kg kitab", "--json", "--model", saved])
    assert [word["word"] for word in json.loads(result.output)["words"]] == ["kitab"]


def test_find_reads_past_short_vowels(saved, tmp_path):
    messages = tmp_path / "messages.txt"
    messages.write_text("یہ خَبَر ہے\n", encoding="utf-8")
    result = runner.invoke(app, ["find", "khabar", str(messages), "--model", saved])
    assert "1: یہ خَبَر ہے  [خَبَر " in result.output


def test_find_reaches_a_word_behind_a_number(saved, tmp_path):
    messages = tmp_path / "messages.txt"
    messages.write_text("5kg cheeni\n", encoding="utf-8")
    result = runner.invoke(app, ["find", "kg", str(messages), "--model", saved])
    assert "1 of 1 messages" in result.output


def test_find_prints_messages_in_both_scripts(saved, tmp_path):
    messages = tmp_path / "messages.txt"
    messages.write_text("koi khaber hai\nkhana garam hai\nیہ خبر ہے\n", encoding="utf-8")
    result = runner.invoke(
        app, ["find", "khabar", str(messages), "--similar", "0.1", "--model", saved]
    )
    assert result.exit_code == 0, result.output
    assert "1: koi khaber hai  [khaber " in result.output
    assert "3: یہ خبر ہے  [خبر " in result.output
    assert "2 of 3 messages" in result.output


def test_find_says_why_a_file_cannot_be_read(saved, tmp_path):
    old = tmp_path / "old.txt"
    old.write_bytes("koi خبر hai\n".encode("cp1256"))
    for path, reason in (
        (old, "is not UTF-8 text"),
        (tmp_path, "cannot read"),
        (tmp_path / "none.txt", "not found"),
    ):
        result = runner.invoke(app, ["find", "khabar", str(path), "--model", saved])
        assert result.exit_code == 2
        assert reason in result.output


def test_find_wants_all_of_several_words_in_any_order(saved, tmp_path):
    messages = tmp_path / "messages.txt"
    messages.write_text(
        "bijli bahar hai\nkitaab ki dukaan kal\nکل کتاب\nkitab naya\n", encoding="utf-8"
    )
    result = runner.invoke(app, ["find", "kal kitab", str(messages), "--model", saved])
    assert result.exit_code == 0, result.output
    *found, total = result.output.splitlines()
    assert [line[0] for line in found] == ["2", "3"]
    assert "kitaab" in found[0].partition("[")[2] and "kal 1.00" in found[0]
    assert total == "2 of 4 messages"


def test_find_wants_a_word(saved, tmp_path):
    result = runner.invoke(app, ["find", "2 ?", str(tmp_path / "x.txt"), "--model", saved])
    assert result.exit_code == 2
    assert "give a word to look for" in result.output


def test_read_before_training_says_what_to_run(tmp_path):
    result = runner.invoke(app, ["read", "kitab", "--model", str(tmp_path / "none.npz")])
    assert result.exit_code == 2
    assert "romanurdu train" in result.output


def test_a_damaged_or_foreign_model_is_explained(saved, tmp_path):
    whole = Path(saved).read_bytes()
    np.savez(tmp_path / "foreign.npz", weights=np.zeros(3))
    foreign = (tmp_path / "foreign.npz").read_bytes()
    for content in (b"", b"junk", whole[: len(whole) // 2], foreign):
        path = tmp_path / "broken.npz"
        path.write_bytes(content)
        result = runner.invoke(app, ["read", "kitab", "--model", str(path)])
        assert result.exit_code == 2
        assert "is not a model this version can read. Run `romanurdu train` again." in result.output


def test_a_model_that_saw_the_test_words_is_refused(saved):
    result = runner.invoke(app, ["evaluate", "words", "--model", saved])
    assert result.exit_code == 2
    assert "has seen the test words" in result.output
