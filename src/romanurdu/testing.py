"""Run the reader, the search and the simple alternatives on the test data."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from romanurdu import clean, data
from romanurdu import evaluate as ev
from romanurdu.baselines import NearestSpelling, letter_table
from romanurdu.model import Guess
from romanurdu.reader import CANDIDATES, Reader
from romanurdu.search import SIMILAR, Index

EDIT_LIMIT = 0.75  # from `romanurdu tune search`
MODEL, WITH_LIST = "chunk model", "chunk model + word list"
IN_CONTEXT = "chunk model + word list + neighbours"


def _table(rows: Sequence[Sequence[str]]) -> str:
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    return "\n".join(
        "  ".join(cell.ljust(width) for cell, width in zip(row, widths, strict=True)).rstrip()
        for row in rows
    )


def _percent(value: float | None) -> str:
    return "none" if value is None else f"{value:.1%}"


def _read_all(words: Sequence[str], pairs: Sequence[data.Pair], reader: Reader) -> dict:
    """What every system makes of every word. The simple ones give one answer and no chance."""
    nearest = NearestSpelling([(pair.roman, pair.urdu) for pair in pairs])
    # The list is sorted by count, so among equally close words the most common one wins.
    listed = NearestSpelling([(word, word) for word in reader.counts])
    letters = dict(zip(words, reader.model.read(words, CANDIDATES), strict=True))
    return {
        "letter table": {word: [Guess(letter_table(word), 1.0)] for word in words},
        "letter table + word list": {
            word: [Guess(listed.read(letter_table(word)), 1.0)] for word in words
        },
        "nearest spelling": {word: [Guess(nearest.read(word), 1.0)] for word in words},
        MODEL: letters,
        WITH_LIST: {word: reader.rank(guesses) for word, guesses in letters.items()},
    }


def test_words(folder: Path, reader: Reader) -> tuple[dict, str]:
    train, test = data.load_pairs(folder, "train"), data.load_pairs(folder, "test")
    raw_train = {pair.urdu for pair in data.raw_pairs(folder, "train")}
    raw_test = list(data.raw_pairs(folder, "test"))
    shared = len(raw_train & {pair.urdu for pair in raw_test})
    del raw_train
    answers = _read_all(sorted({pair.roman for pair in test}), train, reader)
    systems = {name: [found[pair.roman] for pair in test] for name, found in answers.items()}
    result = {
        "overlap": ev.overlap(train, test, shared),
        "test_rows_in_the_word_list": sum(p.urdu in reader.counts for p in test) / len(test),
        **ev.evaluate_words(train, test, systems, MODEL),
        "top1_as_written": {n: ev.as_written(raw_test, answers[n]) for n in (MODEL, WITH_LIST)},
    }
    rows = [["", "all rows", "", "new words", "", ""]]
    rows.append(["", "top 1", "top 5", "top 1", "top 5", "letter errors"])
    for name in systems:
        every, new = result["all_words"][name], result["new_words"][name]
        rows.append(
            [name]
            + [_percent(every[key]) for key in ("top1", "top5")]
            + [_percent(new[key]) for key in ("top1", "top5", "letter_error_rate")]
        )
    return result, _table(rows)


def test_sentences(folder: Path, reader: Reader) -> tuple[dict, str]:
    sentences = data.load_sentences(folder, "test")
    pairs = {split: data.load_pairs(folder, split) for split in data.SPLITS}
    # The makers of the pairs took every validation and test spelling out of training, and with
    # them "hai", "ke" and "aur". A lookup without those would lose before it starts, so it gets
    # all pairs here. The model does not.
    everything = [pair for split in data.SPLITS for pair in pairs[split]]
    alone = _read_all(ev.roman_words(sentences), everything, reader)
    systems = {name: ev.one_by_one(sentences, found) for name, found in alone.items()}
    systems[IN_CONTEXT] = [reader.read_words(text, clean.tokens(text)) for text, _ in sentences]
    result = ev.evaluate_sentences(
        sentences,
        systems,
        {pair.urdu for pair in pairs["train"]} | set(reader.counts),
        data.in_wikipedia(folder, [native for _, native in sentences]),
    )
    rows = [
        ["", "word error rate", "known words right", "new words right", "rate on unlisted text"]
    ]
    for name, scores in result["systems"].items():
        keys = (
            "word_error_rate",
            "known_words_right",
            "new_words_right",
            "word_error_rate_without_those",
        )
        rows.append([name] + [_percent(scores[key]) for key in keys])
    return result, _table(rows)


def test_search(folder: Path, reader: Reader) -> tuple[dict, str]:
    pile = ev.Pile(data.load_pairs(folder, "test"))
    result: dict = {"roman_words": len(pile.roman), "urdu_words": len(pile.urdu)}

    queries = [word for word in pile.roman if pile.other_spellings(word)]
    wanted = [pile.other_spellings(query) for query in queries]
    edits = ev.by_edits(pile.roman, queries)
    index = Index(reader.model, [(word, False) for word in pile.roman])
    sound = ev.by_sound(index, queries)
    result["roman_to_roman"] = {
        "exact match": ev.search_scores(wanted, [set() for _ in queries]),
        "edit distance": ev.search_scores(wanted, ev.at_least(edits, EDIT_LIMIT)),
        "sound": ev.search_scores(wanted, ev.at_least(sound, SIMILAR)),
    }

    # Across scripts there is no spelling to compare, so the letter table translates first.
    tables = {word: letter_table(word) for word in pile.roman}
    written: dict[str, set[str]] = {}
    for roman, urdu in tables.items():
        written.setdefault(urdu, set()).add(roman)
    script = set(pile.urdu)
    meanings = [pile.meanings[word] for word in pile.roman]
    urdu_index = Index(reader.model, [(word, True) for word in pile.urdu])
    result["roman_to_urdu"] = {
        "letter table": ev.search_scores(meanings, [{tables[w]} & script for w in pile.roman]),
        "sound": ev.search_scores(
            meanings, ev.at_least(ev.by_sound(urdu_index, pile.roman), SIMILAR)
        ),
    }
    spellings = [pile.spellings[word] for word in pile.urdu]
    result["urdu_to_roman"] = {
        "letter table": ev.search_scores(spellings, [written.get(w, set()) for w in pile.urdu]),
        "sound": ev.search_scores(
            spellings, ev.at_least(ev.by_sound(index, pile.urdu, is_urdu=True), SIMILAR)
        ),
    }
    rows = [["", "found", "wrong per query", "right among returned"]]
    for direction in ("roman_to_roman", "roman_to_urdu", "urdu_to_roman"):
        for name, scores in result[direction].items():
            rows.append(
                [
                    f"{direction.replace('_', ' ')}, {name}",
                    _percent(scores["found"]),
                    f"{scores['wrong_per_query']:.2f}",
                    _percent(scores["right_among_returned"]),
                ]
            )
    return result, _table(rows)
