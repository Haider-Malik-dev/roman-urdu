"""Download and load word pairs, sentences and Urdu word counts."""

from __future__ import annotations

import gzip
import hashlib
import json
import re
import urllib.request
import zipfile
from collections import Counter
from collections.abc import Iterator, Sequence
from itertools import islice
from pathlib import Path
from typing import NamedTuple

from romanurdu import clean

PAIRS_URL = (
    "https://huggingface.co/datasets/ai4bharat/Aksharantar/resolve/"
    "e418c1fc928d9f5393af33268472cf20c1891be8/urd.zip"
)
DAKSHINA_URL = "https://storage.googleapis.com/gresearch/dakshina/dakshina_dataset_v1.0.tar"


class Part(NamedTuple):
    """A file on the web. Inside a plain tar it is a byte range, so the other 2 GB stay there."""

    url: str
    sha256: str
    size: int
    start: int = 0


FILES = {
    "pairs.zip": Part(
        PAIRS_URL, "5d2b06eccefdfa457b27c03120aec2131e1316368d3439631396f7d3defb7e3a", 17846555
    ),
    "dev.roman.txt": Part(
        DAKSHINA_URL,
        "fb388346c18082b8e12c342d4eec7e4ae0d9eb2af174632bcda23a2e71f17178",
        467130,
        1996726784,
    ),
    "dev.native.txt": Part(
        DAKSHINA_URL,
        "7627893cbd68d8a727cbad7ece87c539cd314366f2247022913cabada03b8227",
        693392,
        2001046528,
    ),
    "test.roman.txt": Part(
        DAKSHINA_URL,
        "ec3bc5ad395ad2ae2048b60825557af20d4a8fa8406de34d0f1863ff3b723360",
        487641,
        2007828992,
    ),
    "test.native.txt": Part(
        DAKSHINA_URL,
        "34eff401f88303cd1090b59d983ac320552839af09f624d437dc691042365b65",
        723547,
        2001740800,
    ),
    "wikipedia.txt.gz": Part(
        DAKSHINA_URL,
        "04c2bb3744e2055ce28cd065fe28a3db748ca0b3d425c41b1aa498ea4aa83cc7",
        23417211,
        1961646080,
    ),
}
SPLITS = ("train", "valid", "test")


class DataError(ValueError):
    """A file is missing or is not what this package expects, with a message that says why."""


class Pair(NamedTuple):
    roman: str
    urdu: str
    source: str


def fetch(part: Part, dest: Path) -> Path:
    """Download one file, continue a broken download, and refuse it if the checksum differs."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_name(dest.name + ".part")
    have = partial.stat().st_size if partial.exists() else 0
    if have < part.size:
        request = urllib.request.Request(part.url)
        if part.start or have:
            request.add_header("Range", f"bytes={part.start + have}-{part.start + part.size - 1}")
        with urllib.request.urlopen(request, timeout=60) as response:
            # A server that ignores the range would send the whole archive from the beginning.
            if request.has_header("Range") and response.status != 206:
                raise DataError(f"{part.url} does not support partial downloads")
            with partial.open("ab") as out:
                while chunk := response.read(1 << 16):
                    out.write(chunk)
        if partial.stat().st_size < part.size:
            raise DataError(f"{dest.name} stopped early")
    digest = hashlib.sha256(partial.read_bytes()).hexdigest()
    if digest != part.sha256:
        partial.unlink()
        raise DataError(f"checksum mismatch for {dest.name}: got {digest}")
    partial.replace(dest)
    return dest


def download(folder: Path, files: dict[str, Part] = FILES) -> Iterator[Path]:
    """Fetch what is not there yet."""
    for name, part in files.items():
        dest = folder / name
        yield dest if dest.exists() else fetch(part, dest)


def _need(folder: Path, name: str) -> Path:
    path = folder / name
    if not path.exists():
        raise DataError(f"{path} not found. Run `romanurdu download` first.")
    return path


def raw_pairs(folder: Path, split: str) -> Iterator[Pair]:
    """The rows of one split as they are in the file."""
    with (
        zipfile.ZipFile(_need(folder, "pairs.zip")) as archive,
        archive.open(f"urd_{split}.json") as lines,
    ):
        for line in lines:
            row = json.loads(line)
            yield Pair(row["english word"], row["native word"], row["source"])


def load_pairs(folder: Path, split: str) -> list[Pair]:
    """Cleaned pairs. A pair that is empty in one script after cleaning is dropped."""
    seen: dict[Pair, None] = {}
    for raw in raw_pairs(folder, split):
        pair = Pair(clean.roman(raw.roman), clean.urdu(raw.urdu), raw.source)
        if pair.roman and pair.urdu:
            seen[pair] = None
    return list(seen)


def load_sentences(folder: Path, split: str) -> list[tuple[str, str]]:
    """Wikipedia sentences typed in Roman letters by people, with the Urdu original."""
    roman, native = (
        _need(folder, f"{split}.{script}.txt").read_text(encoding="utf-8").splitlines()
        for script in ("roman", "native")
    )
    return list(zip(roman, native, strict=True))


def urdu_words(text: str) -> list[str]:
    """The Urdu words of a text, cleaned."""
    return [word for part in re.split(r"[\s۔،؟!.:;()\"'/-]+", text) if (word := clean.urdu(part))]


def wikipedia(folder: Path) -> Iterator[str]:
    """The training half of Urdu Wikipedia, line by line."""
    with gzip.open(_need(folder, "wikipedia.txt.gz"), "rt", encoding="utf-8") as lines:
        yield from lines


def in_wikipedia(folder: Path, texts: Sequence[str]) -> list[bool]:
    """Whether the words of each text occur in Wikipedia, one after the other."""
    wanted = {text: f" {' '.join(urdu_words(text))} " for text in texts}
    found: set[str] = set()
    lines = wikipedia(folder)
    while part := list(islice(lines, 50_000)):
        everything = "\n".join(f" {' '.join(urdu_words(line))} " for line in part)
        found |= {text for text, words in wanted.items() if words in everything}
        wanted = {text: words for text, words in wanted.items() if text not in found}
    return [text in found for text in texts]


def count_words(folder: Path) -> Counter[str]:
    """How often each word occurs in Wikipedia."""
    counts: Counter[str] = Counter()
    for line in wikipedia(folder):
        counts.update(urdu_words(line))
    return counts
