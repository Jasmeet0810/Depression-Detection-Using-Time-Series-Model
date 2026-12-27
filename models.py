"""Compare several models on people they have never seen, and across the two datasets.

    python models.py mumtaz_folder openneuro_folder

Each person is one row: 12 measures at 19 places, with eyes closed and with eyes open.
"""

import sys
from pathlib import Path

import numpy as np
import torch
from scipy.signal import welch

import people
from people import RATE, folds, ridge_scores

EDGES = [(1, 4), (4, 8), (8, 13), (13, 20), (20, 30), (30, 40)]


def measures(windows: np.ndarray) -> np.ndarray:
    """Band shares, background slope, alpha peak and speed, and how irregular the signal is."""
    freq, psd = welch(windows, RATE, nperseg=2 * RATE)
    psd = np.median(psd, axis=0)
    wide = (freq >= 1) & (freq < 40)
    total = psd[:, wide].sum(axis=1)
    shares = [np.log(psd[:, (freq >= a) & (freq < b)].sum(axis=1) / total) for a, b in EDGES]
    fit = (freq >= 2) & (freq <= 40)
    f, log_power = freq[fit], np.log(psd[:, fit])
    line = np.column_stack([np.log(f), np.ones(len(f))])
    base = (f < 7) | (f > 14)  # leave alpha out when fitting the background
    slope = np.linalg.lstsq(line[base], log_power[:, base].T, rcond=None)[0]
    peak = (log_power - (line @ slope).T)[:, (f >= 8) & (f <= 13)].mean(axis=1)
    alpha = (freq >= 7) & (freq <= 13)
    speed = (psd[:, alpha] * freq[alpha]).sum(axis=1) / psd[:, alpha].sum(axis=1)
    share = psd[:, wide] / total[:, None]
    entropy = -(share * np.log(share)).sum(axis=1)
    step, bend = np.diff(windows, axis=2), np.diff(windows, n=2, axis=2)
    mobility = np.sqrt(step.var(axis=2) / windows.var(axis=2))
    complexity = np.sqrt(bend.var(axis=2) / step.var(axis=2)) / mobility
    middle = [np.log(np.median(v, axis=0)) for v in (mobility, complexity)]
    return np.array([*shares, slope[0], peak, speed, entropy, *middle])


def table(folder: str) -> tuple[np.ndarray, np.ndarray]:
    """One row per person. A missing recording is filled with the average of the others."""
    load = people.load_openneuro if (Path(folder) / "participants.tsv").exists() else people.load
    data = load(folder, extra=measures)
    names, first = np.unique(data["people"], return_index=True)
    x = np.full((len(names), 2, *data["extra"].shape[1:]), np.nan)
    for row, name, eyes in zip(data["extra"], data["people"], data["eyes"]):
        x[np.searchsorted(names, name), int(eyes == "EO")] = row
    x = np.where(np.isnan(x), np.nanmean(x, axis=0), x)
    return x.reshape(len(names), -1), data["y"][first]


def scale(x, new):
    centre, spread = x.mean(axis=0), x.std(axis=0) + 1e-9
    return (x - centre) / spread, (new - centre) / spread


def ridge(x, y, new):
    return ridge_scores(x, y, new, np.arange(len(y)))


def lda(x, y, new, parts=10):
    """The 10 strongest patterns, then a straight cut between the two groups."""
    x, new = scale(x, new)
    patterns = np.linalg.svd(x, full_matrices=False)[2][:parts].T
    x, new = x @ patterns, new @ patterns
    ill, well = x[y == 1], x[y == 0]
    spread = (np.cov(ill.T) + np.cov(well.T)) / 2
    spread += 0.1 * np.trace(spread) / parts * np.eye(parts)
    return (new - (ill.mean(axis=0) + well.mean(axis=0)) / 2) @ np.linalg.solve(spread, ill.mean(axis=0) - well.mean(axis=0))


def rbf(x, y, new):
    """Curved boundary. Its two settings are chosen inside the training people only."""
    x, new = scale(x, new)
    target = np.where(y == 1, 1 / (y == 1).mean(), -1 / (y == 0).mean())

    def far(a, b):
        return ((a**2).sum(axis=1)[:, None] + (b**2).sum(axis=1) - 2 * a @ b.T) / a.shape[1]

    unit, lowest, best = np.median(far(x, x)), np.inf, None
    for width in (0.1, 0.5, 2):
        kernel = np.exp(-width * far(x, x) / unit)
        for strength in (0.01, 0.1, 1, 10):
            inverse = np.linalg.inv(kernel + strength * np.eye(len(y)))
            alpha = inverse @ target
            left = target - alpha / np.diag(inverse)  # each person left out in turn
            wrong = np.mean(np.sign(left) != np.sign(target)) + 0.01 * np.mean((left - target) ** 2)
            if wrong < lowest:
                lowest, best = wrong, (width, alpha)
    return np.exp(-best[0] * far(new, x) / unit) @ best[1]


def network(x, y, new):
    x, new = (torch.tensor(v, dtype=torch.float32) for v in scale(x, new))
    target, scores = torch.tensor(y, dtype=torch.float32), 0
    loss = torch.nn.BCEWithLogitsLoss(pos_weight=(1 - target).sum() / target.sum())
    for seed in range(3):
        torch.manual_seed(seed)
        net = torch.nn.Sequential(
            torch.nn.Dropout(0.3), torch.nn.Linear(x.shape[1], 16), torch.nn.GELU(), torch.nn.Dropout(0.5), torch.nn.Linear(16, 1)
        )
        steps = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=0.1)
        for _ in range(80):
            steps.zero_grad()
            loss(net(x)[:, 0], target).backward()
            steps.step()
        net.eval()
        scores = scores + net(new)[:, 0].detach().numpy()
    return scores


MODELS = {"Ridge": ridge, "PCA + LDA": lda, "RBF kernel": rbf, "Small neural network": network}


def marks(scores: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Balanced accuracy in percent, and AUC."""
    ill, well = scores[y == 1], scores[y == 0]
    return 50 * ((ill > 0).mean() + (well <= 0).mean()), (ill[:, None] > well).mean()


def unseen(model, x, y, repeats=5) -> np.ndarray:
    results = []
    for r in range(repeats):
        fold, scores = folds(y, r), np.zeros(len(y))
        for k in np.unique(fold):
            scores[fold == k] = model(x[fold != k], y[fold != k], x[fold == k])
        results.append(marks(scores, y))
    return np.mean(results, axis=0)


def main() -> None:
    first, second = (table(folder) for folder in sys.argv[1:3])
    # Across datasets each one is scaled by itself, because the machines differ. No labels are used.
    level = [scale(x, x)[0] for x, _ in (first, second)]
    print("Balanced accuracy and AUC, always on unseen people\n")
    print(f"{'':22}{'first':>14}{'second':>14}{'1st to 2nd':>14}{'2nd to 1st':>14}")
    for name, model in MODELS.items():
        results = [
            unseen(model, *first),
            unseen(model, *second),
            marks(model(level[0], first[1], level[1]), second[1]),
            marks(model(level[1], second[1], level[0]), first[1]),
        ]
        print(f"{name:22}" + "".join(f"{a:8.1f}% {b:.2f}" for a, b in results))


if __name__ == "__main__":
    main()
