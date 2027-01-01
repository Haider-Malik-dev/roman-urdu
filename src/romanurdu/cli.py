"""Read Urdu typed in English letters, and find a word however it was spelled."""

from __future__ import annotations

import json
import sys
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer

from romanurdu import clean, data, testing, tuning
from romanurdu.reader import BadModel, Reader
from romanurdu.search import SIMILAR, Index
from romanurdu.train import build

app = typer.Typer(no_args_is_help=True, add_completion=False, help=__doc__)

Folder = Annotated[Path, typer.Option("--data", help="Folder written by `romanurdu download`")]
ModelPath = Annotated[Path, typer.Option("--model", help="File written by `romanurdu train`")]
DEFAULT_DATA = Path("data")
DEFAULT_MODEL = Path("models/reader.npz")
TEST_MODEL = Path("models/for-test.npz")


@app.callback()
def use_utf8() -> None:
    """Read Urdu typed in English letters, and find a word however it was spelled."""
    # A Windows console starts in a code page that has no Urdu letters.
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")


def _fail(message: str) -> typer.Exit:
    typer.echo(message, err=True)
    return typer.Exit(2)


def _load(path: Path, command: str = "romanurdu train") -> Reader:
    if not path.exists():
        raise _fail(f"{path} not found. Run `{command}` first.")
    try:
        return Reader.load(path)
    except BadModel as error:
        raise _fail(f"{error}. Run `{command}` again.") from error


@app.command()
def download(folder: Folder = DEFAULT_DATA) -> None:
    """Fetch word pairs, sentences and Wikipedia text (44 MB) and verify the checksums."""
    try:
        for path in data.download(folder):
            typer.echo(f"saved {path}")
    except (data.DataError, OSError) as error:
        raise _fail(f"{error}. Run the command again to continue.") from error


@app.command()
def train(
    folder: Folder = DEFAULT_DATA,
    out: Annotated[Path | None, typer.Option(help="Where to write the model")] = None,
    for_test: Annotated[
        bool, typer.Option("--for-test", help="Leave validation and test words out")
    ] = False,
) -> None:
    """Learn from every word pair and save the reader."""
    splits = ("train",) if for_test else data.SPLITS
    out = out or (TEST_MODEL if for_test else DEFAULT_MODEL)
    try:
        reader = build(folder, splits)
    except data.DataError as error:
        raise _fail(str(error)) from error
    try:
        reader.save(out)
    except OSError as error:
        raise _fail(f"cannot write {out}: {error.strerror}") from error
    typer.echo(f"saved {out}, {len(reader.counts):,} words in the list")


def _chance(value: float) -> str:
    """No reading is certain, so rounding never says 0% or 100%."""
    if value > 0.99:
        return ">99%"
    return f"{value:.0%}" if value >= 0.01 else "<1%"


@app.command()
def read(
    message: Annotated[str, typer.Argument(help="A message, or - to read it from stdin")],
    model: ModelPath = DEFAULT_MODEL,
    alternatives: Annotated[
        int, typer.Option("--top", min=1, max=20, help="List this many readings of every word")
    ] = 1,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Write a Roman Urdu word or message in Urdu script."""
    reader = _load(model)
    text = sys.stdin.read().rstrip("\n") if message == "-" else message
    if alternatives == 1 and not as_json:
        typer.echo(reader.read_message(text))
        return
    tokens = clean.words(text)
    found = zip(tokens, reader.read_words(text, tokens, alternatives), strict=True)
    readings = [(token.text, guesses) for token, guesses in found if not token.is_urdu]
    if as_json:
        rows = [
            {"word": word, "readings": [vars(guess) for guess in guesses]}
            for word, guesses in readings
        ]
        report = {"urdu": reader.read_message(text), "words": rows}
        typer.echo(json.dumps(report, ensure_ascii=False))
        return
    width = max((len(word) for word, _ in readings), default=0)
    for word, guesses in readings:
        listed = "  ".join(f"{guess.urdu} {_chance(guess.chance)}" for guess in guesses)
        typer.echo(f"{word:<{width}}  {listed}")


def _read_text(file: Path) -> str:
    try:
        return sys.stdin.read() if str(file) == "-" else file.read_text(encoding="utf-8-sig")
    except FileNotFoundError as error:
        raise _fail(f"{file} not found") from error
    except UnicodeDecodeError as error:
        raise _fail(f"{file} is not UTF-8 text. Save it as UTF-8 and try again.") from error
    except OSError as error:
        raise _fail(f"cannot read {file}: {error.strerror}") from error


@app.command()
def find(
    words: Annotated[
        str, typer.Argument(help="A word, or several in quotes, in Roman letters or in Urdu script")
    ],
    file: Annotated[Path, typer.Argument(help="Text file with one message per line, or -")],
    model: ModelPath = DEFAULT_MODEL,
    similar: Annotated[
        float, typer.Option(min=0.01, max=1.0, help="Lower finds more, and more wrong ones")
    ] = SIMILAR,
) -> None:
    """Print the messages that hold a word, or all of several, in any spelling and either script."""
    query = list(dict.fromkeys((token.word, token.is_urdu) for token in clean.tokens(words)))
    if not query:
        raise _fail("give a word to look for")
    reader = _load(model)
    lines = _read_text(file).splitlines()
    found = [clean.tokens(line) for line in lines]
    index = Index(reader.model, [(token.word, token.is_urdu) for line in found for token in line])
    matches = index.find(query, similar)
    count = 0
    for number, (line, parts) in enumerate(zip(lines, found, strict=True), 1):
        hits: dict[str, float] = {}
        for token in parts:
            for like in matches:
                if score := like.get((token.word, token.is_urdu)):
                    hits[token.text] = max(score, hits.get(token.text, 0.0))
        said = {(token.word, token.is_urdu) for token in parts}
        if all(said & like.keys() for like in matches):
            count += 1
            scores = ", ".join(f"{text} {score:.2f}" for text, score in hits.items())
            typer.echo(f"{number}: {line}  [{scores}]")
    typer.echo(f"{count} of {len(lines)} messages")


class Part(StrEnum):
    words = "words"
    sentences = "sentences"
    search = "search"


class Step(StrEnum):
    letters = "letters"
    list = "list"
    context = "context"
    search = "search"


def _record(path: Path, name: str, result: object) -> None:
    """Replace one section of a report and keep the others."""
    report = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    report[name] = result
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    typer.echo(f"saved {path}")


def _load_for_test(path: Path) -> Reader:
    reader = _load(path, "romanurdu train --for-test")
    if set(reader.learned_from) != {"train"}:
        raise _fail(f"{path} has seen the test words. Run `romanurdu train --for-test`.")
    return reader


@app.command()
def evaluate(
    part: Annotated[Part, typer.Argument(help="What to test")],
    folder: Folder = DEFAULT_DATA,
    model: ModelPath = TEST_MODEL,
    out: Annotated[Path, typer.Option(help="Where to write the scores")] = Path(
        "reports/scores.json"
    ),
) -> None:
    """Score one part on test data, next to simple ways to do the same job."""
    reader = _load_for_test(model)
    try:
        result, table = getattr(testing, f"test_{part}")(folder, reader)
    except data.DataError as error:
        raise _fail(str(error)) from error
    typer.echo(table)
    _record(out, part, result)


def _cell(key: str, value: str | float) -> str:
    return f"{key} {value:.4g}" if isinstance(value, int | float) else f"{key} {value}"


@app.command()
def tune(
    step: Annotated[Step, typer.Argument(help="Which settings to try")],
    folder: Folder = DEFAULT_DATA,
    model: ModelPath = TEST_MODEL,
    out: Annotated[Path, typer.Option(help="Where to write the results")] = Path(
        "reports/tuning.json"
    ),
) -> None:
    """Try settings on validation words and development sentences. Test data is not read."""
    try:
        if step is Step.letters:
            result = tuning.tune_letters(folder)
        else:
            result = getattr(tuning, f"tune_{step}")(folder, _load_for_test(model))
    except data.DataError as error:
        raise _fail(str(error)) from error
    for row in result:
        typer.echo("  ".join(_cell(key, value) for key, value in row.items()))
    _record(out, step, result)


if __name__ == "__main__":
    app()
