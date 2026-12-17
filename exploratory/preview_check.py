"""Check both complete preview cohorts and display paired effects within each algorithm."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analysis import _save, _style, COLOURS, write_table
from courses import BANKS, MANIFEST
from report import read_run, matrix, crossed, interval
from ski import BUDGET, digest
from training import completed


def checked(stage, algorithm, seed, v, manifest):
    name = completed(f"{stage}_{v}_seed{seed}")
    if not name:
        raise ValueError(f"Missing {stage} {v} {seed}")
    cfg = json.loads(Path("configs", name + ".json").read_text())
    s = cfg["settings"]
    train = json.loads(Path("configs", s["model"] + ".json").read_text())
    path = Path("models", s["model"] + ".zip")
    if path.exists() and digest(path) != train["settings"]["model_sha256"]:
        raise ValueError(f"{name}: local model changed")
    if (cfg["method"] != algorithm or train["method"] != algorithm or train["seed"] != seed
            or s["policy"] != train["settings"] or s["policy"]["steps_done"] != BUDGET
            or s["policy"]["regime"] != v or s["dynamics_sha256"] != digest("slalom.py")
            or s["policy"]["dynamics_sha256"] != s["dynamics_sha256"]):
        raise ValueError(name)
    return read_run(stage, v, seed, manifest)


def summary():
    import matplotlib.pyplot as plt
    manifest = pd.read_csv(MANIFEST)
    rows, behaviour, individual = [], [], []
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.35), sharey=True)
    for ax, (stage, algorithm, seeds) in zip(axes, [("eval", "PPO", range(20)), ("cross", "TD3", range(30, 40))]):
        df = pd.concat([checked(stage, algorithm, s, v, manifest) for s in seeds for v in ("P1", "P2")])
        for bank in BANKS:
            p, q = [100 * matrix(df, v, "finish", bank) for v in ("P1", "P2")]
            assert p.shape == q.shape == (len(seeds), 200)
            diff = (q - p).mean(1)
            lo, hi = crossed(q - p)
            wins, ties, losses = (int(test.sum()) for test in (diff > 0, diff == 0, diff < 0))
            rows.append([algorithm, bank, f"{p.mean():.2f}", f"{q.mean():.2f}", interval(diff),
                         f"[{lo:.2f}, {hi:.2f}]", f"{wins}/{ties}/{losses}"])
            for view in ("P1", "P2"):
                block = df[(df.bank == bank) & (df.view == view)]
                behaviour.append([algorithm, view, bank, str(int(block.finish.sum())), str(len(block)),
                                  f"{block.passed.mean():.2f}", f"{block.brake.mean():.4f}",
                                  *[str(int(block.reason.eq(k).sum())) for k in ("miss", "boundary", "deadline")]])
            if bank != "rhythm":
                continue
            for i, a, b in zip(seeds, p.mean(1), q.mean(1)):
                individual.append([algorithm, str(i), f"{a:.2f}", f"{b:.2f}", f"{b - a:.2f}"])
                ax.plot([0, 1], [a, b], color="#0072B2" if b >= a else "#D55E00", lw=1.1, alpha=.5)
                ax.scatter([0, 1], [a, b], s=10, color=["#0072B2", "#D55E00"], zorder=3)
            ax.plot([0, 1], [p.mean(), q.mean()], color="#202020", marker="D", ms=5, lw=2.1, zorder=4)
            ax.set(xticks=[0, 1], xticklabels=["One gate", "Two gates"], xlim=(-.2, 1.2), ylim=(-4,104),
                   title=f"{algorithm}   ·   {len(seeds)} pairs")
            _style(ax)
    axes[0].set_ylabel("Rhythm courses finished (%)")
    fig.tight_layout()
    _save(fig, "preview_check")
    plt.close(fig)
    print(write_table("preview_check", ["Algorithm", "Bank", "P1 (%)", "P2 (%)", "P2 minus P1 (pp)",
                     "Crossed 95%", "W/T/L"], rows,
                     "Paired 95% intervals over training seeds, then seeds and layouts. Wins, ties and losses count seed pairs within each algorithm."))
    write_table("preview_behaviour", ["Algorithm", "View", "Bank", "Finish", "Starts", "Gates", "Brake",
                "Miss", "Boundary", "Deadline"], behaviour, "Brake is the mean fraction during the first 0.7 seconds.")
    write_table("preview_seeds", ["Algorithm", "Seed", "P1 (%)", "P2 (%)", "Difference (pp)"], individual,
                "Matched training seeds on the original rhythm layouts. Each black diamond shows a mean in the figure.")


if __name__ == "__main__":
    summary()
