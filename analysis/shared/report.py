"""Seed-paired estimates from complete slalom test records."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analysis import _save, _style, bootstrap_ci, COLOURS, summarise, results_table, write_table
from courses import BANKS, PROBES, MANIFEST
from slalom import VIEWS
from training import completed

RAW = Path("results/raw")
REFS = ("pursuit", "lookahead", "random")


def read_run(stage, view, seed, manifest):
    name = completed(f"{stage}_{view}_seed{seed}")
    if not name:
        raise ValueError(f"Missing {stage} {view} {seed}")
    config = json.loads(Path("configs", name + ".json").read_text())
    if config["seed"] != seed or config["settings"]["regime"] != view:
        raise ValueError(name)
    from ski import digest
    if config["settings"]["manifest_sha256"] != digest(MANIFEST):
        raise ValueError(f"{name}: wrong course manifest")
    if config["settings"]["protocol_sha256"] != digest("PROTOCOL.md"):
        raise ValueError(f"{name}: protocol differs")
    df = pd.read_csv(RAW / f"{name}.csv")
    for flip in (0, 1):
        block = df[df.flip == flip]
        expected = manifest if not flip else manifest[manifest.bank.isin(PROBES) & (view == "Pbit")]
        for col in ("bank", "course", "seed"):
            np.testing.assert_array_equal(block[col], expected[col])
    if not np.isfinite(df[["seconds", "score", "return", "passed"]]).all().all():
        raise ValueError(f"Missing scores in {name}")
    if not (df.finish == df.reason.eq("finish")).all():
        raise ValueError(f"Finish flags differ in {name}")
    return df.assign(view=view, training=seed)


def matrix(df, view, col="finish", bank="rhythm", flip=0):
    a = df[(df.view == view) & (df.bank == bank) & (df.flip == flip)]
    return a.pivot(index="training", columns="course", values=col).to_numpy(dtype=float)


def interval(x):
    lo, hi = bootstrap_ci(x)
    return f"{np.mean(x):.2f} [{lo:.2f}, {hi:.2f}]"


def crossed(x):
    """Resample rows and columns independently while retaining all paired contrasts."""
    rng = np.random.default_rng(0)
    n, m = x.shape
    values = []
    for _ in range(100):
        rows = rng.integers(n, size=(100, n))
        cols = rng.integers(m, size=(100, m))
        values.extend(x[rows[:, :, None], cols[:, None, :]].mean(axis=(1, 2)))
    return np.percentile(values, [2.5, 97.5])


def comparisons(df, stage, manifest):
    pairs = [("P2", "P1")]
    if stage == "eval":
        pairs += [("P2", "Pbit"), ("P3", "P2")]
    rows = []
    for bank in BANKS:
        for a, b in pairs:
            def diff(col):
                return matrix(df, a, col, bank) - matrix(df, b, col, bank)
            x = 100 * diff("finish")
            joint = (matrix(df, a, bank=bank) * matrix(df, b, bank=bank)).astype(bool)
            seconds = diff("seconds")
            times = [r[k].mean() for r, k in zip(seconds, joint) if k.any()]
            time = interval(times) if len(times) == len(joint) else "undefined"
            rows.append([bank, f"{a} - {b}", interval(x.mean(1)), interval(diff("passed").mean(1)),
                         str(joint.sum()), time, interval(diff("score").mean(1)),
                         interval((diff("score") + 30 * diff("finish")).mean(1))])
    write_table(stage + "_contrasts", ["Bank","Pair","Finish (pp)","Gates","Joint (n)","Time (s)","60 s loss","30 s loss"],
                rows, "Differences within seed. Time uses joint finishes only. Loss substitutes a fixed time for failures.")
    x = 100 * (matrix(df, "P2") - matrix(df, "P1"))
    lo, hi = crossed(x)
    values = [["P2 - P1", interval(x.mean(1)), f"[{lo:.2f}, {hi:.2f}]"]]
    if stage == "eval":
        z = manifest[manifest.bank == "rhythm"].tight.to_numpy()
        mask = z > np.median(z)
        y = 100 * (matrix(df, "P2") - matrix(df, "Pbit"))
        values.append(["P2 - Pbit, tighter minus wider", interval(y[:, mask].mean(1) - y[:, ~mask].mean(1)), ""])
    print(write_table(stage + "_primary", ["Rhythm", "Seed interval", "Seed and course interval"], values,
                      "Completion difference in percentage points with 95% intervals."))
    write_table(stage + "_pairs", ["Seed", "P2 - P1 (pp)"],
                [[str(i), f"{v:.2f}"] for i, v in zip(sorted(df.training.unique()), x.mean(1))],
                "Primary paired differences on rhythm courses.")


def probes_table(df, views, stage):
    rows = []
    for v in views:
        def heading(bank):
            return matrix(df, v, "heading", bank)
        sign = np.where(matrix(df, v, "seed", "side") % 2, 1., -1.)
        side = sign * (heading("side") - heading("mirror"))
        space = abs(heading("side") - heading("spacing"))
        if v in ("P1", "Pbit"):
            np.testing.assert_array_equal(space, 0)
        if v == "P1":
            np.testing.assert_array_equal(side, 0)
        rows.append([v, interval(side.mean(1)), interval(space.mean(1)),
                     *[interval(100 * matrix(df, v, bank=k).mean(1)) for k in PROBES]])
    write_table(stage + "_probes", ["View", "Side", "Distance", "Original (%)", "Reversed (%)", "Farther (%)"],
                rows, "Heading contrasts at 0.7 seconds in degrees and completion across paired probes.")


def figures(df, views, stage):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.8))
    for j, v in enumerate(views):
        scores = [100 * matrix(df, v, bank=k).mean(1) for k in BANKS]
        m = np.array([a.mean() for a in scores])
        lo, hi = np.array([bootstrap_ci(a) for a in scores]).T
        axes[0].errorbar(np.arange(4) + .13 * (j - 1), m, yerr=np.maximum(0, [m-lo, hi-m]), fmt="o", ms=4, color=COLOURS[v], label=v)
    axes[0].set(xticks=range(4), xticklabels=BANKS, ylabel="Finished (%)", ylim=(-3, 104))
    axes[0].legend(frameon=False, ncol=2, fontsize=7, loc="upper center", bbox_to_anchor=(0.5,-.15))
    diff = 100 * (matrix(df, "P2") - matrix(df, "P1")).mean(1)
    lo, hi = bootstrap_ci(diff)
    axes[1].axhline(0, color="grey", ls="--", lw=1)
    axes[1].scatter(sorted(df.training.unique()), diff, color=COLOURS["P2"], s=14)
    axes[1].axhspan(lo, hi, color=COLOURS["P2"], alpha=.12)
    axes[1].axhline(diff.mean(), color=COLOURS["P2"])
    axes[1].set(xlabel="Training seed", ylabel="Rhythm, P2 minus P1 (pp)")
    for ax in axes:
        _style(ax)
        ax.tick_params(labelsize=8)
    fig.tight_layout()
    _save(fig, stage + "_finish")
    plt.close(fig)
    if stage == "cross":
        return
    reliable = [100 * np.mean([matrix(df, "Pbit", bank=b, flip=f) for b in PROBES], axis=(0, 2)) for f in [0, 1]]
    blind = 100 * np.mean([matrix(df, "P1", bank=b) for b in PROBES], axis=(0, 2))
    p = np.linspace(0, 1, 101)
    y = np.outer(p, reliable[0]) + np.outer(1-p, reliable[1])
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    for label, scores in [("Pbit", y), ("P1", np.tile(blind, (len(p), 1)))]:
        lo, hi = np.array([bootstrap_ci(z) for z in scores]).T
        ax.plot(p, scores.mean(1), color=COLOURS[label], label=label)
        ax.fill_between(p, lo, hi, color=COLOURS[label], alpha=.2, linewidth=0)
    ax.set(xlabel="Probability of a correct turn cue", ylabel="Probe completion (%)")
    ax.legend(frameon=False)
    _style(ax)
    _save(fig, "cue_reliability")
    plt.close(fig)
    write_table("cue_reliability", ["Correct cue (%)", "Pbit finish (%)", "Pbit minus P1 (pp)"],
                [[str(i), interval(y[i]), interval(y[i]-blind)] for i in range(0,101,10)],
                "Expected completion for one cue per approach, with paired 95% seed intervals.")


def report(stage="eval"):
    manifest = pd.read_csv(MANIFEST)
    views, seeds = (VIEWS, range(20)) if stage == "eval" else (("P1", "P2"), range(30,40))
    df = pd.concat([read_run(stage,v,s,manifest) for s in seeds for v in views], ignore_index=True)
    ref = pd.concat([read_run("eval", v, 0, manifest) for v in REFS])
    for bank in BANKS:
        finals = {v: 100 * matrix(df,v,bank=bank).mean(1) for v in views}
        baseline = {v: 100 * matrix(ref,v,bank=bank).mean() for v in REFS}
        results_table(summarise(finals), "1,024,000 steps", baseline, stage + "_" + bank, "Completion (%)")
    comparisons(df, stage, manifest)
    probes_table(df, views, stage)
    figures(df, views, stage)
    if stage == "eval":
        from diagnostics import approach, difficulty, baselines
        from development_results import curves
        approach()
        difficulty(df, manifest)
        baselines(ref)
        curves("ski")


if __name__ == "__main__":
    report()
    if all(completed(f"cross_{v}_seed{s}") for s in range(30,40) for v in ("P1","P2")):
        report("cross")
