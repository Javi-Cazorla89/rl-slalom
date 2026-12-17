"""Observation diagram for the first recorded rhythm course at the start."""
from pathlib import Path

import numpy as np
import pandas as pd

from analysis import _save
from courses import conditions, MANIFEST
from slalom import VIEWS
from training import completed


def diagram():
    import matplotlib.pyplot as plt
    data = pd.read_csv(MANIFEST)
    row = data[data.bank == "rhythm"].iloc[0]
    gates = conditions("rhythm", int(row.seed))["gates"][:3]
    name = completed("validation_seed0")
    with np.load(Path("results/raw", name + ".npz")) as paths:
        path = paths["rhythm_0"]
    fig, axes = plt.subplots(1, 4, figsize=(7, 3.35), sharex=True, sharey=True)
    titles = ["Current gate", "Direction cue", "Two gates", "Three gates"]
    for ax, v, title, n in zip(axes, VIEWS, titles, [1, 1, 2, 3]):
        ax.set_title(v, weight="bold", fontsize=11, pad=14)
        ax.text(.5, 1.01, title, fontsize=8, ha="center", transform=ax.transAxes)
        ax.set(xlim=(-13, 13), ylim=(gates[-1][1] + 6, -5), xticks=[-10, 0, 10])
        ax.set_facecolor("#f4f8fa")
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(labelsize=8, length=0)
        ax.grid(axis="y", color="#e1e9ed", lw=.6)
        ax.plot(path[:, 1], path[:, 2], ls=":", lw=1.2, color="#71828a")
        ax.scatter(0, 0, marker="v", color="#102535", s=32, zorder=4)
        for i, (x, y, w) in enumerate(gates):
            colour = "#0072B2" if i < n else "#b8c5cc"
            ax.plot([x-w, x+w], [y, y], "o-", color=colour, ms=3, lw=2)
            ax.text(x-w-.9, y, str(i+1), ha="right", va="center", color=colour, fontsize=8)
        if v == "Pbit":
            x, y, _ = gates[0]
            dx = 5 * np.sign(gates[1][0] - x)
            ax.annotate("", (x + dx, y + 5), (x, y + 5), arrowprops=dict(color="#D55E00", arrowstyle="-|>", lw=2))
    axes[0].set_ylabel("Downhill distance (m)", fontsize=9)
    fig.supxlabel("Lateral position (m)", fontsize=9)
    fig.tight_layout(pad=.7)
    _save(fig, "preview")
    plt.close(fig)


if __name__ == "__main__":
    diagram()
