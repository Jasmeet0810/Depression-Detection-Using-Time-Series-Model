import numpy as np
import pytest
from scipy.io import savemat

from people import CHANNELS, PLACES, RATE, clean_windows, evaluate, folds, load, network_features, power_features, read_edf, read_set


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


def write_edf(path, seconds=5, seed=None):
    n = 21
    wave = (np.arange(n * seconds * RATE) % 2000 - 1000).astype("<i2")
    if seed is not None:
        wave = np.random.default_rng(seed).integers(-1000, 1000, n * seconds * RATE).astype("<i2")
    wave = wave.reshape(seconds, n * RATE)
    fields = [("ch", 16), ("", 80), ("uV", 8), ("-100", 8), ("100", 8), ("-32768", 8), ("32767", 8), ("", 80), (str(RATE), 8), ("", 32)]
    head = " " * 236 + f"{seconds:<8}{1:<8}{n:<4}" + "".join(f"{v:<{w}}" * n for v, w in fields)
    path.write_bytes(head.encode() + wave.tobytes())
    return n, wave


def test_the_same_recording_under_two_names_is_used_once(tmp_path):
    for name, seed in (("H S1 EC", 1), ("H S2 EC", 2), ("H S3 EC", 1), ("MDD S1 EC", 3)):
        write_edf(tmp_path / f"{name}.edf", seconds=40, seed=seed)
    assert list(load(str(tmp_path))["people"]) == ["H 1", "H 2", "MDD 1"]


def test_reads_an_edf_file(tmp_path):
    path = tmp_path / "a.edf"
    n, wave = write_edf(path)
    data, signals = read_edf(path)
    assert signals == n and data.shape == (CHANNELS, 5 * RATE)
    assert data[1, 0] == pytest.approx((float(wave[0, RATE]) + 32768) / 65535 * 200 - 100)


def write_set(folder, seconds=60):
    """A made-up recording: 20 seconds of nothing, then 20 closed, then 20 open."""
    names = ["EXTRA", *PLACES]
    data = np.random.default_rng(0).normal(size=(len(names), seconds * 500)).astype("<f4")
    data[names.index("FP1")] = 7
    path = folder / "sub-001_task-Rest_run-02_eeg.set"
    data.T.tofile(path.with_suffix(".fdt"))
    events = [{"type": 17, "latency": 1.0}]
    events += [{"type": 11 if t < 40 else 12, "latency": t * 500.0} for t in range(20, 60, 2)]
    channels = [{"labels": n} for n in names]
    savemat(path, {"EEG": {"nbchan": len(names), "srate": 500, "chanlocs": channels, "event": events}})
    return path


def test_reads_the_right_places_and_eye_states(tmp_path):
    signal, eyes = read_set(write_set(tmp_path))
    assert signal.shape == (CHANNELS, 60 * RATE)
    assert signal[0, RATE : -RATE] == pytest.approx(7, abs=0.05)
    assert set(eyes[: 20 * RATE - 1]) == {""}
    assert set(eyes[20 * RATE : 40 * RATE - 1]) == {"EC"}
    assert set(eyes[40 * RATE : 60 * RATE - 1]) == {"EO"}


def test_windows_stay_inside_the_marked_part():
    signal = np.random.default_rng(0).normal(size=(CHANNELS, 60 * RATE))
    keep = np.zeros(60 * RATE, bool)
    keep[18 * RATE : 40 * RATE] = True  # five whole windows: 20 to 40 seconds
    assert len(clean_windows(signal, keep=keep)) == 4  # the noisiest fifth is dropped
