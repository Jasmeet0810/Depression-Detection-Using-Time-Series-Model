"""Made-up data with known answers, so a mistake in the test itself shows up."""

import numpy as np
import pandas as pd
import pytest

from evaluate import MODELS, load, run, split, split_in_order, table


def people_data(signal: float, people=80, rows=8, features=24, seed=0):
    """Each person has their own fingerprint. `signal` is how much the illness really changes."""
    rng = np.random.default_rng(seed)
    who = np.repeat(np.arange(people), rows)
    y = np.repeat(rng.permutation(np.arange(people) % 2), rows)
    x = rng.normal(size=(people, features))[who] + 0.3 * rng.normal(size=(people * rows, features))
    x[:, :6] += signal * y[:, None]
    return x, y.astype(np.int64), who


def mean(results, model, noise=0.0):
    return results[(results.model == model) & (results.noise == noise)].accuracy.mean()


def test_random_split_is_fooled_and_split_by_person_is_not():
    """Nothing here predicts the illness, so a fair score is about 50%."""
    x, y, who = people_data(signal=0)
    assert mean(run(x, y, None, (0.0,), ("LSTM",)), "LSTM") > 90
    assert mean(run(x, y, who, (0.0,), ("LSTM",)), "LSTM") < 65


@pytest.mark.parametrize("name", MODELS)
def test_a_real_signal_is_found_and_strong_noise_hurts(name):
    x, y, who = people_data(signal=2)
    results = run(x, y, who, (0.0, 0.01, 2.0), (name,))
    assert mean(results, name) > 80
    assert abs(mean(results, name) - mean(results, name, 0.01)) < 2  # the notebooks' level: no real change
    assert mean(results, name, 2.0) < mean(results, name) - 8


def test_nobody_is_in_both_parts_and_everyone_is_tested_once():
    _, y, who = people_data(signal=0, people=43)
    folds = split(y, who, seed=1)
    assert sorted(np.concatenate([test for _, test in folds])) == list(range(len(y)))
    for fit, test in folds:
        assert not set(who[fit]) & set(who[test])
        assert 0.35 < y[test].mean() < 0.65


@pytest.mark.parametrize("shift", [0, 1 / 3, 2 / 3])
def test_stretches_never_share_a_person_and_cover_every_row(shift):
    """People have 5 to 40 rows, and the split is not told where they end."""
    rng = np.random.default_rng(3)
    who = np.repeat(np.arange(64), rng.integers(5, 41, 64))
    y = (who < 34).astype(np.int64)
    folds = split_in_order(y, gap=40, shift=shift)
    assert sorted(np.concatenate([test for _, test in folds])) == list(range(len(y)))
    for fit, test in folds:
        assert not set(who[fit]) & set(who[test])
        assert set(y[test]) == set(y[fit]) == {0, 1}


def test_same_seed_gives_the_same_table():
    x, y, who = people_data(signal=1, people=30)
    a, b = (run(x, y, who, (0.0, 1.0), ("LSTM",)) for _ in range(2))
    assert table(a).equals(table(b))


def test_load_reads_people_and_refuses_wrong_information(tmp_path):
    path = tmp_path / "f.csv"
    pd.DataFrame({"a": range(6), "b": 1.0, "who": [1, 1, 2, 2, 3, 3], "MDD": [0, 0, 1, 1, 0, 0]}).to_csv(path, index=False)
    x, y, people = load(path, person="who")
    assert x.shape == (6, 1) and list(people) == [1, 1, 2, 2, 3, 3]
    with pytest.raises(SystemExit, match="both labels"):
        load(path, rows_per_person=3)
    with pytest.raises(SystemExit, match="can't be shared"):
        load(path, rows_per_person=4)
    with pytest.raises(SystemExit, match="no x column"):
        load(path, person="x")
