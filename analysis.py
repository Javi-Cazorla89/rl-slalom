# Summary statistics, tables and figures from Lab 8.
import os

import numpy as np
from scipy import stats

RESULTS = "."
FOLDERS = ("tables", "figures")


def results_folder():
    """Makes the tables and figures folders if they are not there."""
    for f in FOLDERS:
        os.makedirs(os.path.join(RESULTS, f), exist_ok=True)
    return RESULTS


def iqm(x):
    """The interquartile mean: the mean of the middle half of the values (25% trimmed from each end)."""
    return float(stats.trim_mean(np.asarray(x, dtype=float), 0.25))


def bootstrap_ci(x, statistic=np.mean, level=0.95, seed=0):
    """A 95% bootstrap confidence interval for a statistic of the runs, as (low, high). The runs are resampled with
    replacement 10,000 times; the interval holds the middle 95% of the statistic over those resamples."""
    x = np.asarray(x, dtype=float)
    if np.ptp(x) == 0:
        return float(x[0]), float(x[0])
    res = stats.bootstrap((x,), statistic, confidence_level=level, n_resamples=10000, method="percentile",
                          random_state=np.random.default_rng(seed))
    return float(res.confidence_interval.low), float(res.confidence_interval.high)


def summarise(finals):
    """The summary of each method's final test scores, one run per seed. finals is {method: [score of each seed]}.
    Returns {method: {n, mean, ci_mean, median, iqm, ci_iqm, sd, worst, best}}, every interval a 95% bootstrap
    confidence interval."""
    out = {}
    for m, x in finals.items():
        x = np.asarray(x, dtype=float)
        out[m] = {"n": int(len(x)), "mean": float(x.mean()), "ci_mean": bootstrap_ci(x, np.mean),
                  "median": float(np.median(x)), "iqm": iqm(x), "ci_iqm": bootstrap_ci(x, iqm),
                  "sd": float(x.std(ddof=1)) if len(x) > 1 else 0.0, "worst": float(x.min()), "best": float(x.max())}
    return out


def _f(x, d=2):
    return f"{x:.{d}f}"


def results_table(summary, budget_text, baselines=None, name="results",
                  measure="Hopper episode return averaged over ten fixed starts"):
    """Table 2 of the results: one row for each method, with the number of seeds, the mean and its 95% confidence
    interval, the standard deviation, interquartile mean and its interval, and the worst and best seeds.
    A row for each baseline follows. Writes tables/<name>.md and tables/<name>.tex and returns the Markdown."""
    head = ["Method", "Seeds", "Mean [95% CI]", "SD", "IQM [95% CI]", "Min", "Max"]
    rows = []
    for m, s in summary.items():
        rows.append([m, str(s["n"]), f"{_f(s['mean'])} [{_f(s['ci_mean'][0])}, {_f(s['ci_mean'][1])}]",
                     _f(s["sd"]), f"{_f(s['iqm'])} [{_f(s['ci_iqm'][0])}, {_f(s['ci_iqm'][1])}]",
                     _f(s["worst"]), _f(s["best"])])
    for label, value in (baselines or {}).items():
        rows.append([label, "", _f(value), "", "", "", ""])
    return write_table(name, head, rows, f"{measure} after {budget_text}. Intervals are 95% bootstrap intervals over seeds.")


def write_table(name, head, rows, caption):
    """The same table for the repository and the paper."""
    results_folder()
    md = "| " + " | ".join(head) + " |\n|" + "---|" * len(head) + "\n"
    md += "".join("| " + " | ".join(r) + " |\n" for r in rows)
    md += f"\n{caption}\n"
    esc = lambda t: t.replace("%", r"\%")
    tex = [r"\begin{table*}[t]", r"\centering", r"\small",
           r"\caption{" + esc(caption) + "}",
           r"\label{tab:" + name + "}", r"\begin{tabular}{l" + "r" * (len(head) - 1) + "}", r"\toprule",
           " & ".join(esc(h) for h in head) + r" \\", r"\midrule"]
    tex += [" & ".join(esc(x) for x in r) + r" \\" for r in rows]
    tex += [r"\bottomrule", r"\end{tabular}"]
    if len(head) >= 7:
        tex.insert(5, r"\resizebox{\textwidth}{!}{%")
        tex.append("}")
    tex.append(r"\end{table*}")
    with open(os.path.join(RESULTS, "tables", name + ".md"), "w", encoding="utf-8") as f:
        f.write(md)
    with open(os.path.join(RESULTS, "tables", name + ".tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(tex) + "\n")
    return md


# ---------------------------------------------------------------- the figures
COLOURS = {"DDPG": "#0072B2", "TD3": "#D55E00", "DDPG, no noise": "#CC79A7",
           "A": "#0072B2", "B": "#D55E00", "C": "#009E73", "B - C": "#D55E00"}
BASE_COLOURS = ("#555555", "#999999")


def _style(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)


def _save(fig, name):
    results_folder()
    fig.savefig(os.path.join(RESULTS, "figures", name + ".pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(RESULTS, "figures", name + ".png"), dpi=200, bbox_inches="tight")


COLOURS.update(PPO="#0072B2", A2C="#D55E00", P1="#0072B2", Pbit="#009E73", P2="#D55E00", P3="#CC79A7")
