"""Steps 1 and 2 of PLAN.md: does the beta difference show in the first recording, and does it last?

    python check_area.py openneuro_folder
"""

import sys

import numpy as np

from models import marks
from people import BANDS, CHANNELS, PLACES, folds, load_openneuro, read_set

CENTRE = ["C3", "CZ", "C4"]


def beta_share(data: dict[str, np.ndarray], places=CENTRE) -> dict[str, float]:
    """For each person with eyes closed: beta share, averaged over the given places."""
    start = list(BANDS).index("beta") * CHANNELS
    columns = [start + PLACES.index(p) for p in places]
    closed = data["eyes"] == "EC"
    return dict(zip(data["people"][closed], data["power"][closed][:, columns].mean(axis=1)))


def group_effect(value, group, others, rng, rounds=5000) -> tuple[float, float]:
    """Cohen's d after removing the effect of `others`, and a two-sided p from shuffling."""
    base = np.column_stack([np.ones(len(value)), *others])
    clean = np.eye(len(value)) - base @ np.linalg.pinv(base)
    rest, side = clean @ value, clean @ group

    def link(v):
        return np.corrcoef(clean @ v, side)[0, 1]

    real = link(rest)
    chance = np.array([link(rng.permutation(rest)) for _ in range(rounds)])
    share = group.mean()
    return real / np.sqrt((1 - real**2) * share * (1 - share)), (1 + (np.abs(chance) >= abs(real)).sum()) / (rounds + 1)


def one_number(value: np.ndarray, y: np.ndarray, repeats=20) -> np.ndarray:
    """Use a single number as the detector. The cut sits halfway between the two groups in training."""
    results = []
    for r in range(repeats):
        fold, scores = folds(y, r), np.zeros(len(y))
        for k in np.unique(fold):
            known = fold != k
            scores[~known] = value[~known] - (value[known & (y == 1)].mean() + value[known & (y == 0)].mean()) / 2
        results.append(marks(scores, y)[0])
    return np.mean(results), marks(value, y)[1]


def main() -> None:
    from pathlib import Path

    folder, rng, shares, ill = sys.argv[1], np.random.default_rng(0), {}, {}
    for run in ("01", "02"):
        data = load_openneuro(folder, run=run)
        shares[run] = beta = beta_share(data)
        names = np.array(sorted(beta))
        ill.update(zip(data["people"], data["y"]))
        first = {n: np.flatnonzero(data["people"] == n)[0] for n in names}
        take = lambda key: np.array([data[key][first[n]] for n in names], float)  # noqa: E731
        age = take("age")
        age[np.isnan(age)] = np.nanmedian(age)
        # Two kinds of file exist: in one the raw signal wanders over a range hundreds of times larger.
        wide = np.array([np.ptp(read_set(Path(folder) / f"{n}_task-Rest_run-{run}_eeg.set")[0], axis=1).max() > 2e4 for n in names], float)
        value, group = np.array([beta[n] for n in names]), take("y")
        plain = group_effect(value, group, [], rng)
        fair = group_effect(value, group, [take("sex"), age, wide], rng)
        print(f"run {run}: {len(names)} people, wide files {wide[group == 1].mean():.0%} of depressed, {wide[group == 0].mean():.0%} of others")
        print(f"  centre beta: d {plain[0]:.2f} p {plain[1]:.4f}; adjusted for sex, age and file type d {fair[0]:.2f} p {fair[1]:.4f}", flush=True)
    both = sorted(set(shares["01"]) & set(shares["02"]))
    a, b = (np.array([shares[r][n] for n in both]) for r in ("01", "02"))
    print(f"same person an hour later: correlation {np.corrcoef(a, b)[0, 1]:.2f} ({len(both)} people)")
    # Extra, not in the plan.
    score = one_number((a + b) / 2, np.array([ill[n] for n in both]))
    print(f"centre beta alone as the detector, unseen people: balanced accuracy {score[0]:.1f}%, AUC {score[1]:.2f}")


if __name__ == "__main__":
    main()
