"""Detect depression in people the model has never seen, from raw resting EEG.

    python people.py folder_with_edf_files

Data: "MDD Patients and Healthy Controls EEG Data (New)", W. Mumtaz, Figshare 4244171.
One person gives one answer. Every person is in training or in testing, never in both.
"""

import argparse
import re
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt, welch

RATE = 256
CHANNELS = 19
WINDOW = 4 * RATE
BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30)}
PAIRS = [(0, 9), (1, 10), (2, 11), (3, 12), (4, 13), (5, 14), (6, 15), (7, 16)]  # left, right
STRENGTHS = 10.0 ** np.arange(-3, 4)
FOLDS, REPEATS = 5, 20


def read_edf(path: Path) -> tuple[np.ndarray, int]:
    """The 19 scalp channels in microvolts, and how many signals the file holds in all."""
    raw = path.read_bytes()
    signals, records = int(raw[252:256]), int(raw[236:244])
    head = raw[256 : 256 * (signals + 1)].decode("latin1")

    def field(start: int, width: int) -> list[str]:
        return [head[signals * start + width * i :][:width].strip() for i in range(signals)]

    low, high = np.array(field(104, 8), float), np.array(field(112, 8), float)
    dlow, dhigh = np.array(field(120, 8), float), np.array(field(128, 8), float)
    count = np.array(field(216, 8), int)
    data = np.frombuffer(raw, "<i2", offset=256 * (signals + 1))
    data = data[: len(data) // count.sum() * count.sum()].reshape(-1, count.sum())[:records]
    ends = np.cumsum(count)
    out = [data[:, ends[i] - count[i] : ends[i]].ravel() for i in range(CHANNELS)]
    gain = ((high - low) / (dhigh - dlow))[:CHANNELS, None]
    return (np.array(out, float) - dlow[:CHANNELS, None]) * gain + low[:CHANNELS, None], signals


def clean_windows(signal: np.ndarray, low=1.0, high=40.0) -> np.ndarray:
    """Average reference, filter, cut into 4 seconds, and drop the noisiest windows."""
    signal = signal - signal.mean(axis=0)
    signal = sosfiltfilt(butter(4, (low, high), "bandpass", fs=RATE, output="sos"), signal)
    n = signal.shape[1] // WINDOW
    windows = signal[:, : n * WINDOW].reshape(CHANNELS, n, WINDOW).transpose(1, 0, 2)
    peak = np.abs(windows).max(axis=(1, 2))
    return windows[peak <= np.quantile(peak, 0.8)]


def power_features(windows: np.ndarray) -> np.ndarray:
    """Share of power in each band at each place, and the left-right difference."""
    freq, psd = welch(windows, RATE, nperseg=2 * RATE)
    psd = np.median(psd, axis=0)
    total = psd[:, (freq >= 1) & (freq < 30)].sum(axis=1)
    bands = np.array([psd[:, (freq >= a) & (freq < b)].sum(axis=1) for a, b in BANDS.values()])
    share, size = np.log(bands / total), np.log(bands)
    sides = np.array([size[:, right] - size[:, left] for left, right in PAIRS])
    return np.concatenate([share.ravel(), sides.ravel()])


def network_features(windows: np.ndarray) -> np.ndarray:
    """How the places work together in each band: the matrix log of the covariance."""
    out = []
    upper = np.triu_indices(CHANNELS)
    weight = np.where(upper[0] == upper[1], 1, np.sqrt(2))
    for band in BANDS.values():
        x = sosfiltfilt(butter(4, band, "bandpass", fs=RATE, output="sos"), windows)
        cov = np.einsum("wct,wdt->cd", x, x) / (x.shape[0] * x.shape[2])
        cov = cov / np.trace(cov) + 1e-3 / CHANNELS * np.eye(CHANNELS)  # loudness must not matter
        values, vectors = np.linalg.eigh(cov)
        out.append(((vectors * np.log(values)) @ vectors.T)[upper] * weight)
    return np.concatenate(out)


def ridge_scores(x: np.ndarray, y: np.ndarray, new: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Ridge classifier. Its strength is chosen inside the training people only."""
    centre, spread = x.mean(axis=0), x.std(axis=0) + 1e-9
    x, new = (x - centre) / spread, (new - centre) / spread
    kernel, target = x @ x.T / x.shape[1], np.where(y == 1, 1 / (y == 1).mean(), -1 / (y == 0).mean())
    best, lowest = STRENGTHS[0], np.inf
    for strength in STRENGTHS:
        # Leave each person out in turn, in closed form.
        inverse = np.linalg.inv(kernel + strength * np.eye(len(y)))
        alpha, wrong = inverse @ target, 0.0
        for person in np.unique(groups):
            rows = np.flatnonzero(groups == person)
            left = target[rows] - np.linalg.solve(inverse[np.ix_(rows, rows)], alpha[rows])
            wrong += np.mean(np.sign(left) != np.sign(target[rows])) + 0.01 * np.mean((left - target[rows]) ** 2)
        if wrong < lowest:
            best, lowest = strength, wrong
    return new @ x.T / x.shape[1] @ np.linalg.solve(kernel + best * np.eye(len(y)), target)


def folds(people_y: np.ndarray, seed: int) -> np.ndarray:
    """A fold number for each person, with both groups shared out evenly."""
    order = np.random.default_rng(seed).permutation(len(people_y))
    order = order[np.argsort(people_y[order], kind="stable")]
    fold = np.empty(len(order), int)
    fold[order] = np.arange(len(order)) % FOLDS
    return fold


def evaluate(sets: list[np.ndarray], y: np.ndarray, people: np.ndarray, repeats: int = REPEATS) -> dict:
    """Score each person only with models that never met them. Several feature sets are averaged."""
    names, first = np.unique(people, return_index=True)
    truth, scores = y[first], np.zeros((repeats, len(names)))
    for r in range(repeats):
        fold = folds(truth, r)
        for k in range(FOLDS):
            test_people = names[fold == k]
            test = np.isin(people, test_people)
            assert not set(people[~test]) & set(test_people)
            row = np.mean([ridge_scores(x[~test], y[~test], x[test], people[~test]) for x in sets], axis=0)
            for name in test_people:
                scores[r, np.flatnonzero(names == name)[0]] = row[people[test] == name].mean()
    right = (scores > 0) == truth
    ill, well = scores[:, truth == 1], scores[:, truth == 0]
    return {
        "accuracy": right.mean() * 100,
        "spread": right.mean(axis=1).std() * 100,
        "found": right[:, truth == 1].mean() * 100,
        "cleared": right[:, truth == 0].mean() * 100,
        "auc": np.mean([(a[:, None] > b).mean() for a, b in zip(ill, well)]),
        "per_person": dict(zip(names, right.mean(axis=0))),
    }


def load(folder: str) -> dict[str, np.ndarray]:
    rows = {"power": [], "network": [], "y": [], "people": [], "signals": [], "eyes": []}
    for path in sorted(Path(folder).glob("*.edf")):
        match = re.match(r"(MDD|H) S(\d+)\s+(EC|EO)", path.name)
        if not match:
            continue
        signal, signals = read_edf(path)
        windows = clean_windows(signal)
        rows["power"].append(power_features(windows))
        rows["network"].append(network_features(windows))
        rows["y"].append(int(match[1] == "MDD"))
        rows["people"].append(f"{match[1]} {match[2]}")
        rows["signals"].append(signals)
        rows["eyes"].append(match[3])
    return {k: np.array(v) for k, v in rows.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder")
    data = load(parser.parse_args().folder)
    y, people = data["y"], data["people"]
    print(f"{len(y)} recordings from {len(set(people))} people\n")
    tests = {
        "Band power": [data["power"]],
        "Brain network": [data["network"]],
        "Both together": [data["power"], data["network"]],
        "Only the number of signals in the file": [data["signals"][:, None].astype(float)],
    }
    for name, sets in tests.items():
        r = evaluate(sets, y, people)
        print(f"{name:40} {r['accuracy']:.1f}% ± {r['spread']:.1f}  depressed found {r['found']:.0f}%, healthy cleared {r['cleared']:.0f}%, AUC {r['auc']:.2f}")


if __name__ == "__main__":
    main()
