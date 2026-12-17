"""Exploratory results from the logged steering, brake and layout interventions."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analysis import _save, _style, COLOURS, write_table
from report import crossed, interval
from slalom import VIEWS
from training import completed

RAW = Path("results/raw")


def read(name, n):
    name = completed(name)
    if not name:
        raise ValueError("Incomplete diagnostic run")
    df = pd.read_csv(RAW / (name + ".csv"))
    assert len(df) == n
    assert (df.finish == df.reason.eq("finish")).all()
    return df.assign(time=df.seconds.where(df.finish == 1))


def grid(df, col="finish"):
    x = df.pivot(index="seed", columns="start", values=col).to_numpy(dtype=float)
    assert np.isfinite(x).all() and x.shape in ((20, 100), (1, 100))
    return x


def contrast(label, x):
    lo, hi = crossed(x)
    return [label, interval(x.mean(1)), f"[{lo:.2f}, {hi:.2f}]"]


def swaps(df):
    rows = []
    for (bank, steering, braking), a in df.groupby(["bank", "steering", "braking"]):
        rows.append([bank, steering, braking, str(len(a)), str(int(a.finish.sum())), f"{100*a.finish.mean():.2f}",
                     *[f"{a[k].mean():.3f}" for k in ("time", "mean_vy", "mean_brake", "full_turn", "discounted", "loss")]])
    write_table("explore_controls", ["Bank", "Steer", "Brake", "Starts", "Finishes", "%", "Time", "Downhill",
                "Brake fraction", "Full steer", "Discounted", "Loss"], rows,
                "Exploratory. Time in seconds for finishers. All-start means for downhill speed in m/s, brake and steering fractions, discounted return and 60 s loss.")
    a = df[df.bank == "rhythm"]
    def score(steering, braking):
        return 100 * grid(a[(a.steering == steering) & (a.braking == braking)])
    base = score("PPO", "PPO")
    rows = [contrast("PPO steering, 12 vs own", score("PPO", "12") - base),
            contrast("PPO braking, rule vs PPO steering", score("rule", "PPO") - base),
            contrast("PPO steering, own vs off", base - score("PPO", "off"))]
    for b in ["12", "14", "16", "18", "off"]:
        rows.append(contrast(f"PPO vs rule steering, brake {b}", score("PPO", b) - score("rule", b)))
    write_table("explore_swaps", ["Rhythm", "Seed interval", "Seed and course interval"], rows,
                "Exploratory completion differences in percentage points on 100 common layouts. The fixed rule is evaluated once per course.")
    rows = []
    for bank, block in df[df.steering == "PPO"].groupby("bank"):
        for b in ["12", "PPO"]:
            x = block[block.braking == b]
            rows.append([bank, b, interval(grid(x, "discounted").mean(1)), interval(grid(x, "mean_brake").mean(1)),
                         interval(100 * grid(x, "finish").mean(1))])
    write_table("explore_return", ["Layout", "Brake", "Discounted return", "Brake fraction", "Finish (%)"], rows,
                "Same two-gate PPO steering. Discounted return uses the original reward and discount of 0.99.")


def geometry(df):
    rows = []
    for (p, gap, pace, v), a in df.groupby(["reversal", "spacing", "pace", "view"]):
        x = 100 * grid(a)
        rows.append([f"{p:.2f}", gap, pace, v, interval(x.mean(1)), f"{a.mean_vy.mean():.2f}",
                     str(a.finish.sum()), f"{a.time.mean():.2f}"])
    write_table("explore_geometry", ["Reversal", "Spacing", "Brake", "View", "Finish (%)", "Downhill", "Finishes", "Time"],
                rows, "Exploratory paired layouts. Mean downhill speed in m/s across all starts. Time in seconds on finishes only.")
    def score(v, pace="own", spacing="mixed", p=.50):
        a = df[(df.view == v) & (df.reversal == p) & (df.spacing == spacing) & (df.pace == pace)]
        return 100 * grid(a)
    rows = []
    for v in VIEWS:
        rows.append(contrast(v + ", short vs long at 0.50", score(v) - score(v, spacing="long")))
        rows.append(contrast(v + ", 0.50 vs 0.78 on mixed", score(v) - score(v, p=.78)))
    for a, b in [("P2", "P1"), ("P2", "Pbit")]:
        def diff(pace):
            return score(a, pace) - score(b, pace)
        for k in ["12", "14", "16", "18", "own"]:
            rows.append(contrast(f"{a} minus {b} at {k}", diff(k)))
        rows.append(contrast(f"{a} minus {b}, 16 vs 12", diff("16") - diff("12")))
    write_table("explore_geometry_pairs", ["Contrast", "Seed interval", "Seed and course interval"], rows,
                "Exploratory paired differences in percentage points. Default comparisons use own brakes, mixed gaps and 0.50 reversal probability.")


def figure(df, layouts):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.65))
    for j, ax in enumerate(axes):
        if j == 0:
            data = df[(df.bank == "rhythm") & df.braking.isin(["12", "14", "16", "18"])]
            groups = data.groupby("steering")
            key = "braking"
        else:
            data = layouts[(layouts.reversal == .50) & (layouts.spacing == "mixed") & (layouts.pace != "own")]
            groups = data.groupby("view")
            key = "pace"
        for label, a in groups:
            c = {"PPO":"#0072B2", "rule":"#D55E00"}.get(label, COLOURS.get(label))
            series = [100 * grid(a[a[key] == str(b)]) for b in (12, 14, 16, 18)]
            x = np.arange(12, 19, 2)
            lo, hi = np.array([crossed(z) for z in series]).T
            ax.fill_between(x, lo, hi, color=c, alpha=.12, lw=0)
            ax.plot(x, [z.mean() for z in series], marker="o", ms=4, color=c, label=label)
        _style(ax)
        ax.set(xticks=x, ylim=(-4, 105), xlabel="Target downhill speed (m/s)")
        ax.set_title(["A   Same brake, different steering", "B   Same brake, different preview"][j],
                     loc="left", fontsize=11, weight="bold", pad=10)
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.21), ncol=4, frameon=False, fontsize=9, columnspacing=.9)
    axes[0].set_ylabel("Completed courses (%)")
    fig.tight_layout()
    _save(fig, "explore_pace")
    plt.close(fig)


def original():
    runs = []
    for v in VIEWS + ("lookahead", "pursuit"):
        for i in range(20 if v in VIEWS else 1):
            name = completed(f"eval_{v}_seed{i}")
            d = pd.read_csv(RAW / (name + ".csv"))
            a = d[d.bank == "rhythm"].copy()
            assert len(a) == 200 and a.course.nunique() == 200
            runs.append(a.assign(view=v, training=i))
    d = pd.concat(runs)
    ref = d[d.view == "lookahead"].set_index("course")
    rows = []
    for v, a in d.groupby("view"):
        good = a[a.finish == 1]
        delta = good.seconds - good.course.map(ref.seconds)
        miss = a[a.reason == "miss"]
        short = miss.passed.mod(3).ne(0)
        rows.append([v, str(len(a)), str(len(good)), f"{good.seconds.mean():.3f}", f"{delta.mean():.3f}",
                     f"{a.brake.mean():.4f}", str(len(miss)), str(short.sum()), f"{a.score.mean():.2f}"])
    write_table("explore_original", ["View", "Starts", "Finished", "Time", "Time vs rule", "Early brake", "Misses",
                "At short gaps", "Loss"], rows, "Original rhythm tests. Time differences in seconds against lookahead on joint finishes, pooled. Brake fraction over first 0.7 seconds. Loss uses 60 seconds for failure.")
    a = d[d.view == "P2"]
    assert a.reason.isin(["finish", "miss"]).all()
    rows = []
    for group, ids in [("First", [0]), ("Short", [1, 2, 4, 5, 7, 8]), ("Long", [3, 6, 9])]:
        reached = sum((a.passed >= k).sum() for k in ids)
        misses = a.passed.isin(ids).sum()
        rows.append([group, str(reached), str(misses), f"{100*misses/reached:.2f}"])
    write_table("explore_misses", ["Gap", "Reached", "Missed", "Miss (%)"], rows,
                "Original P2 runs on rhythm layouts. Conditional risk per gate reached, pooled over courses and seeds.")


if __name__ == "__main__":
    original()
    controls = read("explore_brakes_seed600000", 21000)
    swaps(controls)
    layouts = read("explore_spacing_seed610000", 64000)
    geometry(layouts)
    figure(controls, layouts)
