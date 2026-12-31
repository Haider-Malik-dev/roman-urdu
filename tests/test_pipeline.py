"""Every command from training to scores, on a tiny copy of the downloaded files."""

import gzip
import json
import zipfile

import pytest
from typer.testing import CliRunner

from romanurdu import data
from romanurdu.cli import app
from tests.conftest import make_pairs

runner = CliRunner()
SENTENCES = [("mera naam kitaab hai.", "میرا نام کتاب ہے۔"), ("aaj raat baarish", "آج رات بارش")]


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    folder = tmp_path_factory.mktemp("data")
    rows = {
        "train": [(roman, urdu, "Dakshina") for roman, urdu in make_pairs()]
        + [("dostkitab", "دوستکتاب", "IndicCorp")] * 3,
        "valid": [("mithai", "مٹھائی", "Dakshina"), ("mithaai", "مٹھائی", "Dakshina")],
        "test": [
            ("qalam", "قلم", "Dakshina"),
            ("kalam", "قلم", "Dakshina"),
            # An Arabic kaf: as written it is new, but the word is in training.
            ("kitaab", "كتاب", "AK-Uni"),
        ],
    }
    with zipfile.ZipFile(folder / "pairs.zip", "w") as archive:
        for split, pairs in rows.items():
            lines = [
                json.dumps({"english word": roman, "native word": urdu, "source": source})
                for roman, urdu, source in pairs
            ]
            archive.writestr(f"urd_{split}.json", "\n".join(lines))
    for split in ("dev", "test"):
        for script, texts in zip(("roman", "native"), zip(*SENTENCES, strict=True), strict=True):
            (folder / f"{split}.{script}.txt").write_text("\n".join(texts), encoding="utf-8")
    with gzip.open(folder / "wikipedia.txt.gz", "wt", encoding="utf-8") as out:
        out.write("میرا نام کتاب ہے۔ آج رات بارش ہے۔\n" * 5 + "ایک\n")
    return folder


@pytest.fixture(scope="module")
def for_test(folder, tmp_path_factory):
    path = tmp_path_factory.mktemp("models") / "for-test.npz"
    result = runner.invoke(app, ["train", "--for-test", "--data", str(folder), "--out", str(path)])
    assert result.exit_code == 0, result.output
    # The one word that is seen once is left out of the list.
    assert "7 words in the list" in result.output
    return path


def run(command, part, folder, model, out):
    result = runner.invoke(
        app,
        [command, part, "--data", str(folder), "--model", str(model), "--out", str(out)],
        catch_exceptions=False,
    )
    assert result.exit_code == 0, result.output
    return result.output


def test_evaluate_fills_one_report(folder, for_test, tmp_path):
    out = tmp_path / "reports" / "scores.json"
    for part in ("words", "sentences", "search"):
        run("evaluate", part, folder, for_test, out)
    report = json.loads(out.read_text(encoding="utf-8"))
    assert set(report) == {"words", "sentences", "search"}
    overlap = report["words"]["overlap"]
    assert overlap["words_shared_as_written"] == 0
    assert overlap["words_shared_after_cleaning"] == 1
    assert report["words"]["new_words"]["chunk model"]["words"] == 2
    assert report["sentences"]["words"] == 7
    assert report["sentences"]["sentences_in_the_word_list_text"] == 2
    assert len(report["sentences"]["systems"]) == 6
    assert report["search"]["roman_to_roman"]["exact match"]["found"] == 0


def test_tune_reads_no_test_data(folder, for_test, tmp_path):
    # Without the test files tuning must still run.
    for name in ("pairs.zip", "dev.roman.txt", "dev.native.txt"):
        (tmp_path / name).write_bytes((folder / name).read_bytes())
    out = tmp_path / "tuning.json"
    for step in ("letters", "list", "context", "search"):
        assert "saved" in run("tune", step, tmp_path, for_test, out)
    report = json.loads(out.read_text(encoding="utf-8"))
    assert {row["order"] for row in report["letters"]} == {4, 5, 6}
    assert {row["neighbours"] for row in report["context"]} == {True, False}
    assert {row["method"] for row in report["search"]} == {"sound", "edit distance"}


def test_training_on_every_split_is_the_default(folder, tmp_path):
    path = tmp_path / "reader.npz"
    result = runner.invoke(app, ["train", "--data", str(folder), "--out", str(path)])
    assert result.exit_code == 0, result.output
    result = runner.invoke(app, ["evaluate", "words", "--data", str(folder), "--model", str(path)])
    assert result.exit_code == 2
    assert "has seen the test words" in result.output
    assert data.SPLITS == ("train", "valid", "test")
