"""Learning curves on the development courses, kept separate from frozen tests."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analysis import _save, write_table
from hopper_results import figure_curves
from ski import RAW, EVERY, BUDGET, PILOT
from slalom import VIEWS
from training import completed


def curves(stage):
    import matplotlib.pyplot as plt
    pilot = stage == "pilot"
    seeds, budget = (range(70, 73), PILOT) if pilot else (range(20), BUDGET)
    steps = np.arange(EVERY, budget + 1, EVERY)
    data = {}
    rows = []
    for v in VIEWS:
        runs = []
        for seed in seeds:
            name = completed(f"{stage}_{v}_seed{seed}")
            config = json.loads(Path("configs", name + ".json").read_text())
            if config["settings"]["steps_done"] != budget or config["settings"]["regime"] != v:
                raise ValueError(name)
            df = pd.read_csv(RAW / (name + ".csv"))
            np.testing.assert_array_equal(df.step, steps)
            runs.append(df)
        data[v] = runs
        last = pd.DataFrame([a.iloc[-1] for a in runs])
        rows.append([v, str(len(seeds)), *[f"{last[k].mean():.2f}" for k in
                     ("standard_finish", "rhythm_finish", "standard_gates", "rhythm_gates", "seconds")]])
    print(write_table(stage + "_development", ["View", "Seeds", "Standard (%)", "Rhythm (%)",
                      "Standard gates", "Rhythm gates", "Elapsed (s)"], rows,
                      f"Development courses only. Means across training seeds after {budget:,} steps."))
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.8), sharey=True)
    for bank, ax in zip(["standard", "rhythm"], axes):
        scores = {v: [d[bank + "_finish"] for d in runs] for v, runs in data.items()}
        figure_curves(scores, steps / 1000, band="sd", ax=ax)
        ax.set(title=bank.capitalize(), ylabel="", ylim=(-3, 104))
        ax.get_legend().remove()
    axes[0].set_ylabel("Development finishes (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, .1, 1, 1))
    _save(fig, stage + "_development")
    plt.close(fig)


if __name__ == "__main__":
    curves("pilot")
    if all(completed(f"ski_{v}_seed{s}") for v in VIEWS for s in range(20)):
        curves("ski")
