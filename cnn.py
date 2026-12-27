"""A small CNN on the raw signal, averaged with PCA + LDA, trained on both recordings of each person.

    python cnn.py openneuro_folder            the main score, set out in PLAN.md
    python cnn.py openneuro_folder --shuffle  the same with shuffled labels

Every person is in training or in testing, never in both, and gives one answer.
"""

import argparse

import numpy as np
import torch
from scipy.signal import decimate
from torch import nn

from models import lda, marks, measures
from people import CHANNELS, folds, load_openneuro

WINDOWS = 26  # at most this many 4-second windows from one recording with eyes closed, and as many open
EPOCHS = 12


def pieces(windows: np.ndarray) -> np.ndarray:
    """Evenly spread windows at 128 samples a second, each scaled to the same loudness."""
    chosen = windows[np.linspace(0, len(windows) - 1, min(len(windows), WINDOWS)).astype(int)]
    chosen = decimate(chosen, 2, axis=2)
    chosen = np.clip(chosen / chosen.std(axis=(1, 2), keepdims=True), -6, 6)
    out = np.full((WINDOWS, *chosen.shape[1:]), np.nan, "f4")  # empty places are dropped later
    out[: len(chosen)] = chosen
    return out


def build(samples: int) -> nn.Module:
    """First layers find rhythms, the next finds where on the head, the last how they change."""
    return nn.Sequential(
        nn.Conv2d(1, 8, (1, 33), padding=(0, 16), bias=False), nn.BatchNorm2d(8),
        nn.Conv2d(8, 16, (CHANNELS, 1), groups=8, bias=False), nn.BatchNorm2d(16), nn.ELU(),
        nn.AvgPool2d((1, 4)), nn.Dropout(0.5),
        nn.Conv2d(16, 16, (1, 17), padding=(0, 8), groups=16, bias=False), nn.Conv2d(16, 16, 1, bias=False),
        nn.BatchNorm2d(16), nn.ELU(), nn.AvgPool2d((1, 8)), nn.Dropout(0.5),
        nn.Flatten(), nn.Linear(16 * (samples // 32), 1),
    )  # fmt: skip


def cnn(x: np.ndarray, y: np.ndarray, new: np.ndarray, seed: int, epochs: int = EPOCHS) -> np.ndarray:
    """Train on windows `x` with labels `y`; give a score to each window in `new`."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    x, new = (torch.tensor(v, dtype=torch.float32)[:, None] for v in (x, new))
    target = torch.tensor(y, dtype=torch.float32)
    net = build(x.shape[-1])
    steps = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=0.05)
    loss = nn.BCEWithLogitsLoss(pos_weight=(1 - target).sum() / target.sum())
    for _ in range(epochs):
        for batch in np.array_split(rng.permutation(len(y)), max(1, len(y) // 64)):
            steps.zero_grad()
            loss(net(x[batch])[:, 0], target[batch]).backward()
            steps.step()
    net.eval()
    with torch.no_grad():
        return torch.cat([net(part)[:, 0] for part in new.split(256)]).numpy()


def collect(folder: str) -> dict[str, np.ndarray]:
    """One entry per person: the 456 measures averaged over both recordings, and all raw windows."""

    def both(windows):
        return np.concatenate([measures(windows).ravel(), pieces(windows).ravel()])

    runs = [load_openneuro(folder, extra=both, run=run) for run in ("01", "02")]
    who = np.concatenate([r["people"] for r in runs])
    eyes = np.concatenate([r["eyes"] for r in runs])
    y = np.concatenate([r["y"] for r in runs])
    extra = np.concatenate([r["extra"] for r in runs])
    split = 12 * CHANNELS
    names, first = np.unique(who, return_index=True)
    table = np.full((len(names), 2, split), np.nan)
    for i, name in enumerate(names):
        for j, state in enumerate(("EC", "EO")):
            rows = (who == name) & (eyes == state)
            if rows.any():
                table[i, j] = extra[rows, :split].mean(axis=0)
    table = np.where(np.isnan(table), np.nanmean(table, axis=0), table).reshape(len(names), -1)
    raw = extra[:, split:].reshape(len(who) * WINDOWS, CHANNELS, -1).astype("f4")
    full = ~np.isnan(raw[:, 0, 0])
    return {"table": table, "y": y[first], "names": names, "raw": raw[full], "raw_people": np.repeat(who, WINDOWS)[full]}


def evaluate(data: dict[str, np.ndarray], y: np.ndarray, repeat: int, epochs: int = EPOCHS) -> dict[str, tuple]:
    names, owner = data["names"], np.searchsorted(data["names"], data["raw_people"])
    fold = folds(y, repeat)
    deep, plain = np.zeros(len(y)), np.zeros(len(y))
    both = np.zeros(len(y))
    for k in np.unique(fold):
        test, rows = fold == k, fold[owner] == k
        assert not set(names[test]) & set(data["raw_people"][~rows])
        windows = cnn(data["raw"][~rows], y[owner[~rows]], data["raw"][rows], repeat, epochs)
        deep[test] = [windows[owner[rows] == i].mean() for i in np.flatnonzero(test)]
        train = data["table"][~test]
        plain[test] = lda(train, y[~test], data["table"][test])
        # Put both on the same size before averaging. The size comes from training people only.
        size = np.abs(lda(train, y[~test], train)).mean()
        both[test] = np.tanh(deep[test]) + np.tanh(plain[test] / size)
    return {"CNN": marks(deep, y), "PCA + LDA": marks(plain, y), "Both together": marks(both, y)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder")
    parser.add_argument("--shuffle", action="store_true")
    parser.add_argument("--repeats", type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args()
    data = collect(args.folder)
    print(f"{len(data['y'])} people, {len(data['raw'])} windows", flush=True)
    results = []
    for r in args.repeats:
        y = np.random.default_rng(100 + r).permutation(data["y"]) if args.shuffle else data["y"]
        results.append(evaluate(data, y, r))
        print(r, {k: f"{a:.1f}% {b:.2f}" for k, (a, b) in results[-1].items()}, flush=True)
    for name in results[0]:
        a, b = np.mean([r[name] for r in results], axis=0)
        print(f"{name:15} balanced accuracy {a:.1f}%, AUC {b:.2f}")


if __name__ == "__main__":
    main()
