"""Test the three models on people they have never seen, with noise that really hurts.

    python evaluate.py features.csv --person subject_id
    python evaluate.py features.csv --rows-per-person 12

What differs from the notebooks:
- All rows from one person stay together, in training or in testing. A random split can put the
  same person in both, and then a model may recognise the person and not the illness.
- Scaling is learned from the training rows only.
- Models train on clean data. Noise goes on the test rows only, at rising levels.
- Five folds give an average and a spread. Always guessing the bigger group is the score to beat.
"""

import argparse

import numpy as np
import pandas as pd
import torch
from torch import nn

LABEL = "MDD"
NOISE = (0.0, 0.01, 0.25, 0.5, 1.0, 2.0)  # 1.0 = as large as a feature's own spread
FOLDS = 5


class LSTMModel(nn.Module):
    """As in the notebook: all features arrive in one time step."""

    def __init__(self, features: int):
        super().__init__()
        self.lstm = nn.LSTM(features, 64, batch_first=True)
        self.head = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 2))

    def forward(self, x):
        return self.head(self.lstm(x.unsqueeze(1))[0][:, -1])


class CNNLSTMModel(nn.Module):
    """As in the notebook: the list of features is read as a sequence."""

    def __init__(self, features: int):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(1, 64, 3), nn.ReLU(), nn.BatchNorm1d(64), nn.MaxPool1d(2), nn.Dropout(0.4)
        )
        self.lstm = nn.LSTM(64, 64, batch_first=True)
        self.head = nn.Sequential(
            nn.BatchNorm1d(64), nn.Linear(64, 32), nn.ReLU(), nn.Dropout(0.4), nn.Linear(32, 2)
        )

    def forward(self, x):
        steps = self.cnn(x.unsqueeze(1)).transpose(1, 2)
        return self.head(self.lstm(steps)[0][:, -1])


class TransformerModel(nn.Module):
    """As in the notebook, with one time step and two attention heads."""

    def __init__(self, features: int):
        super().__init__()
        width = features + features % 2  # two heads need an even width
        self.pad = width - features
        self.norms = nn.ModuleList(nn.LayerNorm(width) for _ in range(3))
        self.attention = nn.MultiheadAttention(width, 2, batch_first=True)
        self.feed = nn.Sequential(nn.Linear(width, 64), nn.ReLU(), nn.Linear(64, width))
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(width, 32), nn.ReLU(), nn.Linear(32, 2))

    def forward(self, x):
        x = self.norms[0](nn.functional.pad(x, (0, self.pad))).unsqueeze(1)
        x = self.norms[1](x + self.attention(x, x, x, need_weights=False)[0])
        x = self.norms[2](x + self.feed(x))
        return self.head(x.mean(1))


class SimpleModel(nn.Linear):
    """Logistic regression: one weight per feature. A deep model should beat it."""

    def __init__(self, features: int):
        super().__init__(features, 2)


MODELS = {"LSTM": (LSTMModel, 20), "Transformer": (TransformerModel, 15), "CNN-LSTM": (CNNLSTMModel, 40), "Logistic regression": (SimpleModel, 20)}


def train(kind, epochs: int, x: np.ndarray, y: np.ndarray, seed: int):
    torch.manual_seed(seed)
    model = kind(x.shape[1])
    optimiser = torch.optim.Adam(model.parameters(), lr=0.001)
    data = torch.utils.data.TensorDataset(torch.tensor(x, dtype=torch.float32), torch.tensor(y))
    # A last batch of one row would break batch normalisation.
    loader = torch.utils.data.DataLoader(data, batch_size=16, shuffle=True, drop_last=len(x) % 16 == 1)
    model.train()
    for _ in range(epochs):
        for rows, answers in loader:
            optimiser.zero_grad()
            nn.functional.cross_entropy(model(rows), answers).backward()
            optimiser.step()
    model.eval()

    def predict(rows: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return model(torch.tensor(rows, dtype=torch.float32)).argmax(1).numpy()

    return predict


def split(y: np.ndarray, people: np.ndarray, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Deal people out to the folds like cards, one label at a time, so every fold has a fair mix."""
    names, first = np.unique(people, return_index=True)
    order = np.random.default_rng(seed).permutation(len(names))
    order = order[np.argsort(y[first][order], kind="stable")]
    fold_of = np.empty(len(names), dtype=int)
    fold_of[order] = np.arange(len(names)) % FOLDS
    fold = fold_of[np.searchsorted(names, people)]
    return [(np.flatnonzero(fold != k), np.flatnonzero(fold == k)) for k in range(FOLDS)]


def run(x: np.ndarray, y: np.ndarray, people: np.ndarray | None, noise=NOISE, names=tuple(MODELS), seed=42):
    """Accuracy of every model in every fold: one row per fold, model and noise level."""
    # A random split is the same thing with every row treated as a new person.
    folds = split(y, np.arange(len(y)) if people is None else people, seed)
    results = []
    for fold, (fit, test) in enumerate(folds):
        centre, spread = x[fit].mean(axis=0), x[fit].std(axis=0)
        spread[spread == 0] = 1
        x_fit, x_test = (x[fit] - centre) / spread, (x[test] - centre) / spread
        # The same noise for every model, so the comparison is fair.
        shake = np.random.default_rng(seed + fold).normal(size=x_test.shape)
        predictors = {n: train(*MODELS[n], x_fit, y[fit], seed + fold) for n in names}
        bigger = np.bincount(y[fit]).argmax()
        predictors["Always the bigger group"] = lambda rows, b=bigger: np.full(len(rows), b)
        for name, predict in predictors.items():
            for level in noise:
                right = (predict(x_test + level * shake) == y[test]).mean()
                results.append({"fold": fold, "model": name, "noise": level, "accuracy": right * 100})
    return pd.DataFrame(results)


def table(results: pd.DataFrame) -> pd.DataFrame:
    grouped = results.groupby(["model", "noise"], sort=False)["accuracy"]
    text = grouped.mean().map("{:.1f}".format) + " ± " + grouped.std().map("{:.1f}".format)
    return text.unstack("noise")


def load(path: str, person: str | None = None, rows_per_person: int | None = None):
    data = pd.read_csv(path)
    if LABEL not in data:
        raise SystemExit(f"{path} has no {LABEL} column.")
    people = None
    if person:
        if person not in data:
            raise SystemExit(f"{path} has no {person} column.")
        people = data.pop(person).to_numpy()
    elif rows_per_person:
        if len(data) % rows_per_person:
            raise SystemExit(f"{len(data)} rows can't be shared out as {rows_per_person} per person.")
        people = np.arange(len(data)) // rows_per_person
    y = data.pop(LABEL).to_numpy(dtype=np.int64)
    if people is not None and (pd.Series(y).groupby(people).nunique() > 1).any():
        raise SystemExit("Some people have both labels, so the person information is wrong.")
    x = data.to_numpy(dtype=float)
    return x[:, x.std(axis=0) > 0], y, people


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv")
    who = parser.add_mutually_exclusive_group()
    who.add_argument("--person", help="column that says who each row came from")
    who.add_argument("--rows-per-person", type=int, help="if each person's rows are together in the file")
    args = parser.parse_args()
    x, y, people = load(args.csv, args.person, args.rows_per_person)
    print(f"{len(y)} rows, {x.shape[1]} features. Accuracy in %, by noise level.\n")
    print("Random split (the same person can be in both parts)")
    print(table(run(x, y, None)).to_string(), "\n")
    if people is None:
        print("No person information given, so the fair test did not run. The scores above may be too high.")
        return
    print(f"Split by person ({len(set(people))} people, nobody in both parts)")
    print(table(run(x, y, people)).to_string())


if __name__ == "__main__":
    main()
