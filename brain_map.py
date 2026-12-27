"""Draw where on the head beta waves differ between depressed and not depressed people.

    python brain_map.py mumtaz_folder openneuro_folder brain_map.png

Each value is Cohen's d for the share of beta power (13 to 30 Hz) with eyes closed: the gap between
the two group averages, measured in standard deviations. EEG is measured on the scalp, so this shows
areas of the head, not exact structures inside the brain.
"""

import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from scipy.interpolate import RBFInterpolator

from people import BANDS, CHANNELS, PLACES, load, load_openneuro

# Left-right and back-front position of each place, on a head of radius 1.
SPOTS = {
    "FP1": (-0.28, 0.85), "FP2": (0.28, 0.85), "F7": (-0.73, 0.52), "F3": (-0.38, 0.45), "FZ": (0, 0.42),
    "F4": (0.38, 0.45), "F8": (0.73, 0.52), "T7": (-0.9, 0), "C3": (-0.45, 0), "CZ": (0, 0), "C4": (0.45, 0),
    "T8": (0.9, 0), "P7": (-0.73, -0.52), "P3": (-0.38, -0.45), "PZ": (0, -0.42), "P4": (0.38, -0.45),
    "P8": (0.73, -0.52), "O1": (-0.28, -0.85), "O2": (0.28, -0.85),
}  # fmt: skip
COLOURS = LinearSegmentedColormap.from_list("gap", ["#2a78d6", "#f0efec", "#e34948"])
INK, QUIET = "#0b0b0b", "#52514e"


def beta_gap(data: dict[str, np.ndarray]) -> np.ndarray:
    """Cohen's d at each place. Above zero: more beta in the depressed group."""
    closed = data["eyes"] == "EC"
    beta = data["power"][:, list(BANDS).index("beta") * CHANNELS :][:, :CHANNELS]
    ill, well = (beta[closed & (data["y"] == k)] for k in (1, 0))
    return (ill.mean(axis=0) - well.mean(axis=0)) / np.sqrt((ill.var(axis=0) + well.var(axis=0)) / 2)


def draw(axis, gap: np.ndarray, title: str, note: str) -> None:
    spots = np.array([SPOTS[p] for p in PLACES])
    line = np.linspace(-1, 1, 300)
    x, y = np.meshgrid(line, line)
    smooth = RBFInterpolator(spots, gap, smoothing=0.01)(np.column_stack([x.ravel(), y.ravel()])).reshape(x.shape)
    limit = np.abs(gap).max()
    image = axis.contourf(x, y, smooth, levels=np.linspace(-limit * 1.15, limit * 1.15, 31), cmap=COLOURS, extend="both")
    head = plt.Circle((0, 0), 1, fill=False, color=QUIET, lw=2)
    axis.add_patch(head)
    image.set_clip_path(head)
    axis.plot([-0.1, 0, 0.1], [0.99, 1.12, 0.99], color=QUIET, lw=2)
    for (a, b), value in zip(spots, gap):
        axis.text(a, b, f"{value:.1f}", ha="center", va="center", fontsize=9, color=INK)
    axis.text(0, 1.17, "Front", ha="center", fontsize=9, color=QUIET)
    axis.text(0, -1.13, "Back", ha="center", fontsize=9, color=QUIET)
    axis.set_title(title, fontsize=13, color=INK, pad=14)
    axis.text(0, -1.32, note, ha="center", fontsize=10, color=QUIET)
    axis.set(xlim=(-1.2, 1.2), ylim=(-1.42, 1.3), aspect="equal")
    axis.axis("off")


def main() -> None:
    first, second, out = sys.argv[1:]
    figure, axes = plt.subplots(1, 3, figsize=(14, 6), facecolor="#fcfcfb")
    heads = (
        (load(first), "First lab"),
        (load_openneuro(second, run="01"), "Second lab, other people"),
        (load_openneuro(second, run="02"), "Same people, an hour later"),
    )
    for axis, (data, name) in zip(axes, heads):
        gap = beta_gap(data)
        closed = data["eyes"] == "EC"
        ill, well = (data["y"][closed] == 1).sum(), (data["y"][closed] == 0).sum()
        draw(axis, gap, name, f"{ill} depressed, {well} not depressed")
        print(name, {p: round(float(g), 2) for p, g in zip(PLACES, gap)})
    figure.suptitle("Beta waves are higher in the depressed group, all three times", fontsize=16, color=INK, y=0.98)
    figure.text(0.5, 0.055, "Numbers: gap between the groups in standard deviations, eyes closed. Red: more beta in the depressed group.",
                ha="center", fontsize=10, color=QUIET)
    figure.text(0.5, 0.02, "Each head has its own colour scale. The gap is much smaller in the second lab.", ha="center", fontsize=10, color=QUIET)
    figure.subplots_adjust(top=0.85, bottom=0.09, left=0.02, right=0.98)
    figure.savefig(out, dpi=170, facecolor=figure.get_facecolor())


if __name__ == "__main__":
    main()
