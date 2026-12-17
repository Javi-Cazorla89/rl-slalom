"""Rebuild follow-up contrasts, behaviour summaries and figures from complete course records."""
import csv
from pathlib import Path

import numpy as np
import pandas as pd

import follow_eval as ev
from analysis import _save, _style, bootstrap_ci, write_table, COLOURS
from follow_ski import config
from ski import RAW, digest
from training import completed

METRICS = ("finish", "seconds", "passed", "brake", "downhill", "saturated", "target",
           "impulse", "heading", "exit_speed", "second", "return")
PAIRS = [f"pair{entry}_{gap}" for entry in (14, 17) for gap in (12, 23)]


def read(check=False):
    """Controller by bank, with rows ordered by training seed and columns by layout."""
    prefix = "tiny" if check else "follow"
    lock = completed(prefix + "_selection_seed0")
    if not lock:
        raise ValueError("No frozen selection")
    choose = config(lock)
    code = ev.sources()
    if choose["checksums"] != code:
        raise ValueError("Study source changed")
    for name, sha in choose["inputs"].items():
        if digest(RAW / (name + ".csv")) != sha:
            raise ValueError(name)
    data = {}
    seen = []
    for arm, seed in ev.members("test"):
        name = completed(f"{prefix}_test_{arm}_seed{seed}")
        if not name:
            raise ValueError(f"Missing test for {arm} seed {seed}")
        cfg = config(name)
        if cfg["checksums"] != code or cfg["selection"] != lock:
            raise ValueError(name)
        df = pd.read_csv(RAW / (name + ".csv"))
        if not df.training.eq(seed).all() or not df.finish.eq(df.reason.eq("finish")).all():
            raise ValueError(name)
        if not np.isfinite(df[["seconds", "passed", "downhill", "brake", "impulse", "heading", "return"]]).all().all():
            raise ValueError(name)
        expected = {(label, bank): value for label, value in ev.settings_for(arm, choose["selected"])
                    for bank in ev.BANKS}
        if arm in ev.PREVIEW:
            expected.update({(arm, bank): 0 for bank in PAIRS})
        groups = df.groupby(["label", "bank"], sort=False)
        if set(groups.groups) != set(expected):
            raise ValueError(name)
        for key, block in groups:
            label, bank = key
            starts = ev.PROBE if bank in PAIRS else ev.TEST
            np.testing.assert_array_equal(block.start, list(starts))
            assert block.setting.eq(expected[key]).all()
            x = block[list(METRICS)].to_numpy(dtype=float)
            data.setdefault(key, []).append(x)
        seen.append((name, len(df)))
    panels = {}
    for key, blocks in data.items():
        a = np.stack(blocks)
        d = {col: a[:, :, j] for j, col in enumerate(METRICS)}
        for p in (30, 60):
            d[f"loss{p}"] = np.where(d["finish"], d["seconds"], p)
        panels[key] = d
    print(len(seen), "test records,", sum(n for _, n in seen), "episodes checked")
    return panels, lock


def paired(x):
    """Mean and 95% intervals with paired rows and, separately, paired rows and columns."""
    from report import crossed
    x = np.asarray(x, dtype=float)
    a, b = bootstrap_ci(x.mean(axis=1))
    c, d = crossed(x)
    return [f"{x.mean():.3f}", f"[{a:.3f}, {b:.3f}]", f"[{c:.3f}, {d:.3f}]"]


def mean(x):
    return f"{np.nanmean(x):.3f}" if np.isfinite(x).any() else "—"


def training_summary(check=False):
    """Compare exposure under equal interaction budgets, using the final complete attempt only."""
    import json
    prefix = "tiny" if check else "follow"
    rows = []
    for arm in ev.ARMS:
        seconds, resets, short = [], [], []
        for i in ev.SEEDS:
            name = completed(f"{prefix}_{arm}_seed{i}")
            cfg = json.loads(Path("configs", name + ".json").read_text())
            settings = cfg["settings"]
            log = pd.read_csv(RAW / (name + ".csv"))
            steps = settings["steps_done"]
            every = settings["record_every"]
            np.testing.assert_array_equal(log.step, np.arange(every, steps + 1, every))
            if not np.isfinite(log.to_numpy(dtype=float)).all():
                raise ValueError(f"{name}: missing training measurements")
            assert log.resets.iloc[-1] == sum(settings["episodes_by_stream"])
            assert log.short_resets.iloc[-1] == sum(settings["short_by_stream"])
            seconds.append(cfg["seconds"])
            resets.append(log.resets.iloc[-1])
            short.append(log.short_resets.iloc[-1])
        rows.append([arm, str(len(resets)), str(steps), mean(np.asarray(seconds)), f"{sum(seconds)/3600:.3f}",
                     f"{np.mean(resets):.1f}", f"{100 * sum(short)/sum(resets):.2f}"])
    write_table("follow_compute", ["Arm", "Seeds", "Steps per run", "Seconds per run", "Worker hours",
                "Mean starts", "Short (%)"], rows, "Completed training only. Starts include the current episode in each stream. Worker hours sum elapsed times across runs.")


def figures(panels):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.2))
    for j, (prefix, title) in enumerate([("base", "Standard"), ("mix", "Mixed"), ("pace", "Target speed")]):
        for k, view in enumerate(("1", "Bit", "2")):
            scores = 100 * panels[prefix + view, "rhythm"]["finish"].mean(1)
            lo, hi = bootstrap_ci(scores)
            x = k + (j-1)*.19
            col = list(COLOURS[v] for v in ("P1", "Pbit", "P2"))[j]
            axes[0].plot([x, x], [lo, hi], lw=1.6, color=col)
            axes[0].scatter(x, scores.mean(), color=col, label=title if k == 0 else None)
    axes[0].set(xticks=range(3), xticklabels=["P1", "Pbit", "P2"], ylim=(-3, 104),
                ylabel="Finishes (%)", title="Rhythm courses")
    for j, (arm, title) in enumerate([("mix2", "Fixed, hidden"), ("fixedSeen", "Fixed, shown"),
                                      ("randBlind", "Random, hidden"), ("randSeen", "Random, shown")]):
        grip = [8, 9.5, 11.25, 13]
        points = [100 * panels[arm, b]["finish"].mean(1) for b in ("low", "ice", "intermediate", "rhythm")]
        colour = COLOURS[("P1", "Pbit", "P2", "P3")[j]]
        lo, hi = np.asarray([bootstrap_ci(x) for x in points]).T
        axes[1].plot(grip, [x.mean() for x in points], marker="o", ms=3, label=title, color=colour)
        axes[1].fill_between(grip, lo, hi, color=colour, alpha=.12)
    axes[1].set(xticks=grip, xlabel="Grip limit (m/s²)", title="Two-gate control", ylim=(-3, 104))
    for ax in axes:
        _style(ax)
        ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, -.27), ncol=2, fontsize=7)
    fig.tight_layout()
    _save(fig, "follow_spacing_grip")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.2))
    labels = ["mix2", "pace2", "mix14", "hybrid", "rule12", "fixed", "geometry"]
    for ax, bank in zip(axes, ["rhythm", "ice"]):
        for j, label in enumerate(labels):
            d = panels[label, bank]
            x = d["loss60"].mean(1)
            col = COLOURS["P1" if j < 4 else "P2"]
            if len(x) > 1:
                ax.scatter(x, np.full(len(x), j), color=col, s=8, alpha=.25)
            ax.scatter(x.mean(), j, color=col, s=23, marker="D")
        ax.set(yticks=range(len(labels)), yticklabels=labels, xlabel="Loss per start (s)", title=bank.capitalize())
        ax.invert_yaxis()
        _style(ax)
    fig.tight_layout()
    _save(fig, "follow_pacing")
    plt.close(fig)


def performance(panels):
    rows, behaviour = [], []
    for (label, bank), a in sorted(panels.items()):
        if bank in PAIRS:
            continue
        done = a["finish"].astype(bool)
        rows.append([bank, label, str(done.sum()), str(done.size), mean(100*done), mean(a["seconds"][done]),
                     mean(a["loss30"]), mean(a["loss60"])])
        behaviour.append([bank, label, *[mean(a[k]) for k in ("passed", "brake", "saturated", "downhill", "target", "return")]])
    write_table("follow_scores", ["Bank", "Controller", "Finished", "Starts", "Finish (%)", "Time", "30 s", "60 s"],
                rows, "Time is pooled over finishes. Loss includes every start, with failure penalties of 30 and 60 seconds.")
    write_table("follow_behaviour", ["Bank", "Controller", "Gates", "Brake", "Full steer", "Downhill", "Target", "Return"],
                behaviour, "Episode means. Brake and saturated steering are fractions. Speeds are in m/s.")


def comparisons(panels):
    rows, details, seeds = [], [], []
    def compare(bank, a, b):
        x, y = panels[a, bank], panels[b, bank]
        joint = (x["finish"] * y["finish"]).astype(bool)
        time = x["seconds"] - y["seconds"]
        details.append([bank, a, b, str(joint.sum()), mean(time[joint]), mean(x["passed"] - y["passed"]),
                        mean(x["brake"] - y["brake"]), mean(x["downhill"] - y["downhill"])])
        for col, scale in (("finish", 100), ("loss60", 1), ("loss30", 1)):
            diff = scale * (x[col] - y[col])
            rows.append([bank, a, b, col, *paired(diff)])
            if len(diff) > 1:
                seeds.extend([bank, a, b, col, str(i), f"{z:.6f}"] for i, z in zip(ev.SEEDS, diff.mean(1)))

    for bank in ("standard", "mixed", "rhythm"):
        for suffix in ("1", "Bit", "2"):
            compare(bank, "mix" + suffix, "base" + suffix)
        compare(bank, "mix14", "base14")
        compare(bank, "mix2", "mixBit")
    for bank in ("rhythm", "fast", "ice"):
        for a, b in [("pace2", "mix2"), ("hybrid", "geometry"), ("geometry", "fixed"), ("hybrid", "fixed"),
                     ("mix14", "rule12"), ("adaptive", "hybrid"), ("direct", "hybrid"), ("pace2", "geometry"),
                     ("pace2", "paceBit"), ("hybrid", "mix2")]:
            compare(bank, a, b)
    for bank in ("low", "ice", "intermediate", "rhythm"):
        for a, b in [("randBlind", "mix2"), ("randSeen", "fixedSeen"), ("randSeen", "randBlind"),
                     ("fixedSeen", "mix2"), ("geometryTrue", "geometry"), ("fixedTrue", "fixed"),
                     ("rule12True", "rule12")]:
            compare(bank, a, b)
        gap = 100 * (panels["randSeen", bank]["finish"] - panels["randBlind", bank]["finish"]
                     - panels["fixedSeen", bank]["finish"] + panels["mix2", bank]["finish"])
        rows.append([bank, "Shown effect random", "Shown effect fixed", "finish", *paired(gap)])
    write_table("follow_pairs", ["Bank", "A", "B", "Metric", "A minus B", "Seed interval", "Crossed interval"],
                rows, "Finish in percentage points, loss in seconds. Paired 95% intervals. For two fixed rules only course resampling is informative.")
    write_table("follow_joint", ["Bank", "A", "B", "Joint n", "Time", "Gates", "Brake", "Downhill"],
                details, "A minus B. Joint finish time in seconds, other differences across all starts.")
    with Path("tables/follow_seeds.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["bank", "a", "b", "metric", "seed", "difference"])
        w.writerows(seeds)
    return rows


def probes(panels):
    rows, contrasts = [], []
    for v in ev.PREVIEW:
        for entry in (14, 17):
            a, b = [panels[v, f"pair{entry}_{gap}"] for gap in (12, 23)]
            for gap, d in ((12, a), (23, b)):
                rows.append([v, str(entry), str(gap), mean(d["impulse"]), mean(d["heading"]), mean(d["exit_speed"]),
                             str(np.isfinite(d["exit_speed"]).sum()), mean(100*d["second"]), mean(100*d["finish"])])
            for col in ("impulse", "exit_speed", "heading", "second", "finish"):
                delta = a[col] - b[col]
                if v.endswith(("Bit", "1")) and col in ("impulse", "exit_speed", "heading"):
                    np.testing.assert_array_equal(a[col], b[col])
                if col == "exit_speed" and not np.isfinite(delta).all():
                    contrasts.append([v, str(entry), "exit speed", "undefined", "", ""])
                    continue
                if col in ("finish", "second"):
                    delta *= 100
                if col == "heading":
                    delta = np.abs(delta)
                contrasts.append([v, str(entry), col.replace("_", " "), *paired(delta)])
    for group in ("base", "mix", "pace"):
        for entry in (14, 17):
            for col in ("finish", "second", "impulse"):
                def change(v):
                    return panels[group + v, f"pair{entry}_12"][col] - panels[group + v, f"pair{entry}_23"][col]
                x = (change("2") - change("Bit")) * (1 if col == "impulse" else 100)
                contrasts.append([group + "2 minus Bit", str(entry), col, *paired(x)])
    write_table("follow_probes", ["Arm", "Entry", "Gap", "Impulse", "Heading", "Exit", "Exit n", "Two gates (%)", "Finish (%)"],
                rows, "Impulse through 0.9 s in m/s. Heading in degrees. Exit is speed after the first crossing action where observed. Paired exit estimates require all crossings.")
    write_table("follow_probe_pairs", ["Arm", "Entry", "Metric", "Difference", "Seed interval", "Crossed interval"],
                contrasts, "Short minus long gap. Heading uses absolute differences. Completion in percentage points. Paired 95% intervals.")
    return contrasts


def report(check=False):
    panels, lock = read(check)
    training_summary(check)
    performance(panels)
    rows = comparisons(panels)
    pairs = probes(panels)
    figures(panels)
    chosen = pd.read_csv(RAW / (lock + ".csv"))
    write_table("follow_selection", ["Family", "Setting", "Loss", "Chosen"],
                [[r.family, str(r.setting), f"{r.loss:.3f}", str(r.selected)] for r in chosen.itertuples()],
                "Development losses for all four candidates per family. Selection preceded all held-out scores.")
    keys = [("rhythm", "mix2", "base2", "finish"), ("rhythm", "pace2", "mix2", "loss60"),
            ("ice", "randBlind", "mix2", "finish"), ("rhythm", "hybrid", "geometry", "loss60")]
    summary = [[*key, *next(r[4:] for r in rows if tuple(r[:4]) == key)] for key in keys]
    gap = next(r for r in pairs if r[:3] == ["mix2 minus Bit", "17", "finish"])
    summary.insert(2, ["17 m/s", "mix2 gap effect", "mixBit gap effect", "finish", *gap[3:]])
    print(write_table("follow_main", ["Condition", "A", "B", "Metric", "A minus B", "Seed 95%", "Crossed 95%"],
                      summary, "First row primary. Finish in percentage points, loss in seconds. Gap effect is short minus long. Intervals are pointwise."))


if __name__ == "__main__":
    report()
