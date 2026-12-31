import gzip
import hashlib
import json
import zipfile

import pytest

from romanurdu import data


def write_zip(folder, rows):
    with zipfile.ZipFile(folder / "pairs.zip", "w") as archive:
        for split in data.SPLITS:
            lines = [
                json.dumps({"native word": urdu, "english word": roman, "source": "Dakshina"})
                for roman, urdu in rows.get(split, [])
            ]
            archive.writestr(f"urd_{split}.json", "\n".join(lines))


def test_pairs_are_cleaned_and_listed_once(tmp_path):
    write_zip(tmp_path, {"train": [("Kitab", "كتاب"), ("kitab", "کتاب"), ("...", "کتاب")]})
    assert data.load_pairs(tmp_path, "train") == [data.Pair("kitab", "کتاب", "Dakshina")]
    assert data.load_pairs(tmp_path, "test") == []


def test_words_are_counted_without_punctuation(tmp_path):
    with gzip.open(tmp_path / "wikipedia.txt.gz", "wt", encoding="utf-8") as out:
        out.write("یہ کتاب ہے۔\nکتاب، کتاب 1947\n")
    assert data.count_words(tmp_path) == {"یہ": 1, "کتاب": 3, "ہے": 1}


def test_missing_file_says_what_to_run(tmp_path):
    with pytest.raises(data.DataError, match="romanurdu download"):
        data.load_pairs(tmp_path, "train")


def test_a_changed_file_is_refused(tmp_path):
    source = tmp_path / "source.zip"
    source.write_bytes(b"not the dataset")
    part = data.Part(source.as_uri(), "0" * 64, 15)
    with pytest.raises(data.DataError, match="checksum"):
        data.fetch(part, tmp_path / "data" / "pairs.zip")
    assert list((tmp_path / "data").iterdir()) == []


def test_a_server_that_ignores_the_byte_range_is_refused(tmp_path, monkeypatch):
    class Whole:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return None

    monkeypatch.setattr(data.urllib.request, "urlopen", lambda *_, **__: Whole())
    with pytest.raises(data.DataError, match="partial"):
        data.fetch(data.Part("https://example.com/a.tar", "0" * 64, 5, 10), tmp_path / "a.txt")


def test_a_broken_download_continues(tmp_path, monkeypatch):
    text = b"0123456789"
    asked = []

    class Stops:
        status = 206

        def __init__(self, request, **_):
            asked.append(request.get_header("Range"))
            start = int(asked[-1].split("=")[1].split("-")[0]) - 100
            self.left = [text[start : start + 6]]

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return None

        def read(self, _):
            return self.left.pop() if self.left else b""

    monkeypatch.setattr(data.urllib.request, "urlopen", Stops)
    part = data.Part("https://example.com/a.tar", hashlib.sha256(text).hexdigest(), 10, 100)
    with pytest.raises(data.DataError, match="stopped early"):
        data.fetch(part, tmp_path / "a.txt")
    assert data.fetch(part, tmp_path / "a.txt").read_bytes() == text
    assert asked == ["bytes=100-109", "bytes=106-109"]


def test_download_keeps_files_that_are_there(tmp_path):
    text = b"one"
    source = tmp_path / "source.txt"
    source.write_bytes(text)
    part = data.Part(source.as_uri(), hashlib.sha256(text).hexdigest(), len(text))
    folder = tmp_path / "data"
    assert [p.name for p in data.download(folder, {"a.txt": part})] == ["a.txt"]
    source.unlink()
    assert [p.read_bytes() for p in data.download(folder, {"a.txt": part})] == [text]


def test_a_sentence_is_looked_for_as_whole_words_in_a_row(tmp_path):
    with gzip.open(tmp_path / "wikipedia.txt.gz", "wt", encoding="utf-8") as out:
        out.write("میرا نام کتاب ہے۔\nآج رات بارش ہے\n")
    texts = ["نام، کتاب", "نام ہے", "آج را", "ہے آج", "رات بارش"]
    assert data.in_wikipedia(tmp_path, texts) == [True, False, False, False, True]
