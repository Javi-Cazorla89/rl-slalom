"""Illustrate the first paired approach and the cost of finishing a difficult course."""
import numpy as np
import pandas as pd

from analysis import _save, _style, COLOURS, write_table
from courses import conditions
from ski import RAW
from slalom import VIEWS
from training import completed


def approach(seed=0):
    """Show the first matched test pair for one prespecified training seed."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 4, figsize=(7.1, 4.2), sharex="row", sharey="row")
    for j, v in enumerate(VIEWS):
        name = completed(f"eval_{v}_seed{seed}")
        data = pd.read_csv(RAW / f"{name}_traces.csv")
        ax, bx = axes[:, j]
        for bank, colour in [("side", "#0072B2"), ("mirror", "#D55E00")]:
            a = data[(data.course == 0) & (data.flip == 0) & (data.bank == bank)]
            gates = conditions(bank, int(a.seed.iloc[0]))["gates"]
            x, y, w = gates[1]
            ax.plot([x-w, x+w], [y, y], color=colour, lw=2.2)
            style = "-" if bank == "side" else "--"
            ax.plot(a.x, a.y, style, color=colour, lw=1.5)
            b = a[a.t <= 1.2]
            bx.plot(b.t, np.degrees(np.arctan2(b.vx, b.vy)), style, color=colour, lw=1.5)
        x, y, w = gates[0]
        ax.plot([x-w, x+w], [y, y], color="black", lw=2.2)
        ax.set(title=v, xlim=(-12, 12), ylim=(37, -1), xticks=[-8, 0, 8], xlabel="Across (m)")
        bx.axvline(.7, ls=":", color=".3", lw=.9)
        bx.set(xlabel="Time (s)", xticks=[0, .7, 1.2])
        for item in (ax, bx):
            _style(item)
            item.tick_params(labelsize=8)
    axes[0, 0].set_ylabel("Downhill (m)")
    axes[1, 0].set_ylabel("Heading (degrees)")
    fig.tight_layout(pad=.5)
    _save(fig, "paired_approach")
    plt.close(fig)


def difficulty(df, manifest):
    import matplotlib.pyplot as plt
    courses = manifest.loc[manifest.bank == "rhythm", ["course", "tight"]]
    races = df[df.bank == "rhythm"].merge(courses, on="course", validate="many_to_one")
    threshold = courses.tight.median()
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(7, 3))
    rows = []
    for j, (side, block) in enumerate(races.groupby(races.tight > threshold)):
        ax = axes[j]
        label = "Tighter" if side else "Wider"
        for v in VIEWS:
            data = block[block.view == v]
            x = data.groupby("training").finish.mean() * 100
            y = data[data.finish == 1].groupby("training").seconds.mean().reindex(x.index)
            ax.scatter(x, y, s=14, label=v, alpha=.72, color=COLOURS[v])
            time = f"{y.mean():.2f}" if y.count() else "undefined"
            rows.append([label, v, f"{x.mean():.1f}", str(int(data.finish.sum())), str(len(data)),
                         time, str(y.count()), f"{data.score.mean():.2f}"])
        ax.set(xlabel="Finishes (%)", xlim=(-3, 103), title=label + " turns")
        _style(ax)
    axes[0].set_ylabel("Time on finishes (s)")
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    _save(fig, "difficulty")
    plt.close(fig)
    write_table("difficulty", ["Turns", "View", "Finish (%)", "Finishes", "Starts", "Time (s)", "Seeds", "Loss (s)"],
                rows, "Time averages within finishers then across seeds with any finish. Loss includes every start.")


def baselines(df):
    rows = []
    for (bank, view), block in df.groupby(["bank", "view"]):
        good = block[block.finish == 1]
        seconds = f"{good.seconds.mean():.2f}" if len(good) else "undefined"
        rows.append([bank, view, str(len(good)), str(len(block)), f"{block.passed.mean():.2f}", seconds,
                     f"{block.score.mean():.2f}"])
    write_table("reference_scores", ["Bank", "Rule", "Finishes", "Starts", "Gates", "Time (s)", "Loss (s)"],
                rows, "Fixed controls. Time uses finishes only. Loss assigns 60 seconds to each failure.")
