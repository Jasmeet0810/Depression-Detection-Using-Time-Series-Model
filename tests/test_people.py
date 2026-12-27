import numpy as np
import pytest

from people import CHANNELS, RATE, evaluate, folds, network_features, power_features, read_edf


def made_up(signal, people=60, features=40, seed=0):
    """Two recordings each. Everyone has a fingerprint; `signal` is the true difference."""
    rng = np.random.default_rng(seed)
    who = np.repeat(np.arange(people), 2)
    y = np.repeat(rng.permutation(np.arange(people) % 2), 2)
    x = rng.normal(size=(people, features))[who] + 0.2 * rng.normal(size=(2 * people, features))
    x[:, :8] += signal * y[:, None]
    return x, y, who


def test_fingerprints_alone_score_like_guessing():
    x, y, who = made_up(signal=0)
    assert 35 < evaluate([x], y, who, repeats=3)["accuracy"] < 65


def test_a_real_difference_is_found():
    x, y, who = made_up(signal=1.5)
    result = evaluate([x], y, who, repeats=3)
    assert result["accuracy"] > 85 and result["auc"] > 0.9


def test_every_fold_has_both_groups():
    y = np.array([0] * 30 + [1] * 33)
    fold = folds(y, 0)
    assert all(5 <= y[fold == k].sum() <= 8 and 5 <= (1 - y[fold == k]).sum() <= 7 for k in range(5))


def test_loudness_does_not_change_the_features():
    windows = np.random.default_rng(0).normal(size=(6, CHANNELS, 4 * RATE))
    for features in (power_features, network_features):
        assert features(windows) == pytest.approx(features(windows * 3), abs=1e-6)


def test_reads_an_edf_file(tmp_path):
    n, records = 21, 5
    wave = (np.arange(n * records * RATE) % 2000 - 1000).astype("<i2").reshape(records, n * RATE)
    fields = [("ch", 16), ("", 80), ("uV", 8), ("-100", 8), ("100", 8), ("-32768", 8), ("32767", 8), ("", 80), (str(RATE), 8), ("", 32)]
    head = " " * 236 + f"{records:<8}{1:<8}{n:<4}" + "".join(f"{v:<{w}}" * n for v, w in fields)
    path = tmp_path / "a.edf"
    path.write_bytes(head.encode() + wave.tobytes())
    data, signals = read_edf(path)
    assert signals == n and data.shape == (CHANNELS, records * RATE)
    assert data[1, 0] == pytest.approx((float(wave[0, RATE]) + 32768) / 65535 * 200 - 100)
