import numpy as np

from romanurdu.ngram import END, START, fit

A, B, C = 2, 3, 4
WORDS = np.array([[A, B, C], [A, B, -1], [B, C, -1], [A, B, C], [C, -1, -1]])


def after(model, history):
    state = np.array([model.start])
    for chunk in history:
        _, state = model.step(state, np.array([chunk]))
    chunks = np.array([c for c in range(model.size) if c != START])
    logp, _ = model.step(np.repeat(state, len(chunks)), chunks)
    return dict(zip(chunks.tolist(), np.exp(logp).tolist(), strict=True))


def test_chances_after_any_history_add_up():
    for weight in (np.ones(5), np.array([1, 0.3, 0.3, 1, 0.3])):
        model = fit(WORDS, weight, size=5, order=3)
        for history in ([], [A], [A, B], [B], [C, C, A], [C, B, A, B]):
            assert np.isclose(sum(after(model, history).values()), 1, atol=1e-5)


def test_seen_history_beats_the_overall_mix():
    model = fit(WORDS, np.ones(5), size=5, order=3)
    assert after(model, [A])[B] > after(model, [C])[B]
    assert after(model, [A, B])[C] > after(model, [A, B])[A]


def test_weight_moves_the_chances():
    even = fit(WORDS, np.ones(5), size=5, order=3)
    heavy = fit(WORDS, np.array([1, 9, 1, 1, 1]), size=5, order=3)
    assert after(heavy, [A, B])[END] > after(even, [A, B])[END]
