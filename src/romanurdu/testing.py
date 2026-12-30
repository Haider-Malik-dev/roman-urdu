"""Run the reader, the search and the simple alternatives on the test data."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from romanurdu import data
from romanurdu import evaluate as ev
from romanurdu.baselines import NearestSpelling, letter_table
from romanurdu.model import Guess
from romanurdu.reader import CANDIDATES, Reader
from romanurdu.search import SIMILAR, Index

EDIT_LIMIT = 0.75  # from `romanurdu tune search`
MODEL, WITH_LIST = "chunk model", "chunk model + word list"


def _table(rows: Sequence[Sequence[str]]) -> str:
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    return "\n".join(
        "  ".join(cell.ljust(width) for cell, width in zip(row, widths, strict=True)).rstrip()
        for row in rows
    )


def _certain(words: Sequence[str]) -> ev.Readings:
    return [[Guess(word, 1.0)] if word else [] for word in words]


def test_words(folder: Path, reader: Reader) -> tuple[dict, str]:
    train, test = data.load_pairs(folder, "train"), data.load_pairs(folder, "test")
    raw_train = {pair.urdu for pair in data.raw_pairs(folder, "train")}
    raw_test = {pair.urdu for pair in data.raw_pairs(folder, "test")}
    result = {"overlap": ev.overlap(train, test, len(raw_train & raw_test))}
    del raw_train
    typed = [pair.roman for pair in test]
    distinct = sorted(set(typed))
    raw = dict(zip(distinct, reader.model.read(distinct, CANDIDATES), strict=True))
    listed = {word: reader.rank(guesses) for word, guesses in raw.items()}
    nearest = NearestSpelling([(pair.roman, pair.urdu) for pair in train])
    closest = {word: nearest.read(word) for word in distinct}
    systems = {
        "letter table": _certain([letter_table(word) for word in typed]),
        "nearest spelling": _certain([closest[word] for word in typed]),
        MODEL: [raw[word] for word in typed],
        WITH_LIST: [listed[word] for word in typed],
    }
    result |= ev.evaluate_words(train, test, systems, MODEL)
    result["test_words_in_the_word_list"] = sum(p.urdu in reader.counts for p in test) / len(test)
    result["confidence_with_word_list"] = ev.confidence(
        [pair.urdu for pair in test], systems[WITH_LIST]
    )
    rows = [["", "all rows", "", "new words", "", ""]]
    rows.append(["", "top 1", "top 5", "top 1", "top 5", "letter errors"])
    for name in systems:
        every, new = result["all_words"][name], result["new_words"][name]
        rows.append(
            [name]
            + [f"{every[key]:.1%}" for key in ("top1", "top5")]
            + [f"{new[key]:.1%}" for key in ("top1", "top5", "letter_error_rate")]
        )
    return result, _table(rows)


def test_sentences(folder: Path, reader: Reader) -> tuple[dict, str]:
    train = data.load_pairs(folder, "train")
    nearest = NearestSpelling([(pair.roman, pair.urdu) for pair in train])

    result = ev.evaluate_sentences(
        data.load_sentences(folder, "test"),
        {
            "letter table": lambda words: _certain([letter_table(word) for word in words]),
            "nearest spelling": lambda words: _certain([nearest.read(word) for word in words]),
            MODEL: lambda words: reader.model.read(words, 1),
            WITH_LIST: lambda words: reader.read(words, 1),
        },
        {pair.urdu for pair in train} | set(reader.counts),
    )
    rows = [["", "word error rate", "known words right", "new words right"]]
    for name, scores in result["systems"].items():
        keys = ("word_error_rate", "known_words_right", "new_words_right")
        rows.append([name] + [f"{scores[key]:.1%}" for key in keys])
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
                    f"{scores['found']:.1%}",
                    f"{scores['wrong_per_query']:.2f}",
                    f"{scores['right_among_returned']:.1%}",
                ]
            )
    return result, _table(rows)
