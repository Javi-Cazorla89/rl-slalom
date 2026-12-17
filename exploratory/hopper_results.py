# The learning curves and results table, adapted from Lab 8.
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analysis import BASE_COLOURS, COLOURS, RESULTS, _save, _style, bootstrap_ci, results_table, summarise
from hopper import FULL, METHODS, SEEDS, TEST_EVERY, TEST_SEEDS


def figure_curves(curves, steps, baselines=None, band="ci95", name="fig1_learning_curves", ax=None):
    """Figure 1: the learning curve of each method, the mean test score over seeds at each test, against the number
    of environment steps (thousands). curves is {method: array of shape (seeds, tests)}. band is the shaded
    region: "ci95" (95% bootstrap confidence interval of the mean), "sd" (one standard deviation either side), or
    None. A dashed line for each baseline. Saved as PDF (vector) and PNG."""
    import matplotlib.pyplot as plt
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(3.5, 2.6))
    for m, c in curves.items():
        c = np.asarray(c, dtype=float)
        mean = c.mean(axis=0)
        col = COLOURS.get(m, None)
        ax.plot(steps, mean, color=col, linewidth=1.6, label=f"{m} (n = {len(c)})",
                linestyle=":" if "no noise" in m else "-")
        if band == "ci95":
            lo, hi = zip(*[bootstrap_ci(c[:, j]) for j in range(c.shape[1])])
            ax.fill_between(steps, lo, hi, color=col, alpha=0.2, linewidth=0)
        elif band == "sd":
            sd = c.std(axis=0, ddof=1)
            ax.fill_between(steps, mean - sd, mean + sd, color=col, alpha=0.2, linewidth=0)
    for (label, value), col in zip((baselines or {}).items(), BASE_COLOURS):
        ax.axhline(value, color=col, linestyle="--", linewidth=1.0, label=label)
    ax.set_xlabel("Training steps (thousands)")
    ax.set_ylabel("Mean episode return")
    ax.set_xlim(0, steps[-1])
    _style(ax)
    ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2)
    if own:
        _save(fig, name)
        return None
    return ax


# ---------------------------------------------------------------- the Hopper comparison
def read_run(method, seed, steps):
    """Mean return at each test for one complete run, in training step order."""
    name = f"hopper_{method}_seed{seed}"
    files = sorted(Path(RESULTS, "configs").glob(f"{name}*.json"))
    complete = []
    for p in files:
        config = json.loads(p.read_text())
        settings = config["settings"]
        if config["source"] != "hopper" or config["seed"] != seed or settings["status"] != "complete":
            continue
        if config["method"] != method or settings["steps_done"] != steps[-1] or settings["test_seeds"] != list(TEST_SEEDS):
            raise ValueError(f"{name}: configuration differs from the evaluation schedule")
        complete.append(p.stem)
    if len(complete) != 1:
        raise ValueError(f"{name}: expected one complete run, found {len(complete)}")
    df = pd.read_csv(Path(RESULTS, "results/raw", complete[0] + ".csv"))
    expected = pd.MultiIndex.from_product([steps, TEST_SEEDS])
    df = df.set_index(["step", "reset_seed"]).sort_index()
    if not df.index.equals(expected) or not np.isfinite(df["return"]).all():
        raise ValueError(f"{name}: missing, duplicate or invalid evaluation")
    if not (df["method"].eq(method) & df["seed"].eq(seed)).all():
        raise ValueError(f"{name}: wrong method or training seed")
    return df.groupby(level="step")["return"].mean().to_numpy()


def hopper_results():
    """The learning curves and the differences in final return, paired by training seed."""
    steps = np.arange(TEST_EVERY, FULL + 1, TEST_EVERY)
    curves = {m: np.array([read_run(m, s, steps) for s in SEEDS]) for m in METHODS}
    random = read_run("random", TEST_SEEDS.start, [0])[0]
    finals = {m: c[:, -1] for m, c in curves.items()}
    # Resampling these differences keeps both trained policies for each seed together.
    finals["PPO - A2C"] = finals["PPO"] - finals["A2C"]
    for m in METHODS:
        finals[f"{m} - random"] = finals[m] - random
    late = {m: c[:, -5:].mean(axis=1) for m, c in curves.items()}
    late["PPO - A2C"] = late["PPO"] - late["A2C"]
    results_table(summarise(late), "averaging the final five evaluations", name="hopper_late")
    baselines = {"Random": random}
    figure_curves(curves, steps / 1000, baselines, name="hopper_curves")
    return results_table(summarise(finals), f"{FULL:,} training steps", baselines, name="hopper_results")


if __name__ == "__main__":
    print(hopper_results())
