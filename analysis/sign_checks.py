"""Rebuild the direction study panels and exploratory checks from the paired episode records."""
from pathlib import Path
import json

import numpy as np
import pandas as pd

from replication.charts import plot, line, dot, label
from sign_eval import VIEWS, SEEDS, tests, verified
from sign_report import read, summarise_runs, interval, show

OUT = Path("work/rebuilt")


def sensitivity(x):
    """Distribution of paired completion differences and means leaving out one training triple at a time."""
    x = np.asarray(x, dtype=float)
    a = x.mean(axis=1)
    omit = (a.sum() - a) / (len(a) - 1)
    return dict(wins=int(sum(a > 0)), ties=int(sum(a == 0)), losses=int(sum(a < 0)),
                median=float(np.median(a)), omit_min=float(min(omit)), omit_max=float(max(omit)))


def diagnostics(df):
    def matrix(view, pace, field="completion"):
        d = df[(df.view == view) & (df.pace == pace)]
        return d.pivot(index="seed", columns="layout", values=field).to_numpy(dtype=float)

    d = {}
    for v in VIEWS:
        d[v+"_change"] = interval(matrix(v, 16) - matrix(v, 12))
    for a, b in [("P2", "Pbit"), ("Pbit", "P1")]:
        d[a+"_"+b] = sensitivity(matrix(a, 16) - matrix(b, 16))
    for v in ("Pbit", "P2"):
        for field in ("loss", "loss30"):
            # Each sampled course has one fixed-rule loss shared by all sampled actors.
            d[v+"_"+field] = interval(matrix(v, 16, field) - matrix("lookahead", 12, field))
    d["speed_gap"] = interval(matrix("Pbit", 16, "vy") - matrix("P1", 16, "vy"))
    d["relative_to_rule"] = interval(matrix("Pbit", 16) - matrix("lookahead", 16))
    (OUT / "sensitivity.json").write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")
    g = df.assign(no_gate=df.gates.eq(0)).groupby(["view", "seed", "pace"])
    counts = g.reason.value_counts().unstack(fill_value=0)
    counts["no_gate"] = g.no_gate.sum()
    counts["brake"] = g.brake.mean()
    counts.to_csv(OUT / "outcomes.csv")


def resets():
    """Training resets in each logged block of 51,200 decisions, including unsuccessful descents."""
    data = {}
    for i in SEEDS:
        name = verified("P2", i, model=False)
        log = pd.read_csv(Path("results/raw", name + ".csv"))
        assert np.array_equal(log.step, np.arange(1, 21)*51200)
        data[i] = np.diff(log.episodes, prepend=0)
    df = pd.DataFrame(data, index=log.step)
    df.to_csv(OUT / "resets.csv")
    return df


def comparison(d, blocks):
    """P2 exposure by training block and the two separate estimates of the pace interaction."""
    s = plot()
    label(s, -24, 152, r"\textbf{A \quad P2 resets per 51,200 decisions}", "ink,anchor=west")
    for j in (170, 250, 430, 1000, 2300):
        y = 44*np.log(j/150)
        line(s, [(0, y), (175, y)], "gridcol,line width=.4pt")
        label(s, -4, y, f"{j:,}", "muted,anchor=east")
    for i in (1, 5, 10, 15, 20):
        label(s, (i-1)*175/19, -6, str(i), "muted")
    label(s, 88, -20, "Training block")
    for i in blocks:
        c = "muted!42,line width=.65pt"
        if i in (207, 209, 212, 215):
            c = "orangeB,line width=1.1pt"
        elif i in (203, 216):
            c = "teal,dashed,line width=1.2pt"
        line(s, zip(np.linspace(0, 175, len(blocks)), 44*np.log(blocks[i]/150)), c)
    last = blocks.iloc[-1]
    middle = ((last > 300) & (last < 600)).sum()
    low = (last < 200).sum()
    for y, t, col in [(121, "215", "orangeB"), (47, f"{middle} runs", "muted"), (7, f"{low} runs", "orangeB")]:
        label(s, 179, y, t, col+",anchor=west")

    old = pd.read_csv(OUT / "estimates.csv", index_col="key")
    label(s, 236, 152, r"\textbf{B \quad P2 minus P1 completion}", "ink,anchor=west")
    for j in range(-40, 51, 20):
        x = 363 + 1.8*j
        line(s, [(x, 0), (x, 121)], "gridcol,line width=.4pt" if j else "muted,line width=.8pt")
        label(s, x, -7, str(j).replace("-", "−"), "muted")
    label(s, 372, -21, "Percentage points")
    for x, c, t in [(292, "muted", "Original pairs"), (380, "blueA", "Fresh triples")]:
        dot(s, x, 135, c, 2.7)
        label(s, x+5, 135, t, c+",anchor=west")
    for y, title, first, fresh in [(102, "12 m/s", "h12", "P2_P1_12"), (61, "16 m/s", "h16", "P2_P1_16"),
                                   (20, "Change", "interaction", "interaction")]:
        label(s, 282, y, title, "ink,anchor=east")
        a = old.loc[first, ["mean","lo","hi"]].to_numpy(dtype=float)
        b = np.array([d[fresh][k] for k in ("mean","low","high")])
        for z, col, r in [(y+6,"muted",a), (y-6,"blueA",b)]:
            m, lo, hi = 363 + 1.8*r
            line(s, [(lo,z), (hi,z)], col+",line width=1pt")
            for x in (lo, hi):
                line(s, [(x,z-2.5), (x,z+2.5)], col+",line width=.8pt")
            dot(s, m, z, col, 2.8)
    (OUT / "comparison.tex").write_text("\n".join(s+[r"\end{tikzpicture}"])+"\n")


def table(number, header, rows):
    cols = "l" + "r"*(len(rows[0])-1)
    s = [r"{\tstyle\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}"+cols+r"@{}}",
         r"\toprule", header+r"\\", r"\midrule"]
    for row in rows:
        if number == 7 and row[1] == "P1" and row[0] != "Learned":
            s.append(r"\addlinespace[2pt]")
        s.append(" & ".join(row).replace("-", "−")+r"\\")
    s += [r"\bottomrule", r"\end{tabular*}\par}"]
    (OUT / f"table{number}.tex").write_text("\n".join(s)+"\n")


def rebuild():
    df = pd.concat([read(v, i) for v, i in tests()])
    d, seeds, scores, _ = summarise_runs(df)
    reference = json.loads(Path("tables/sign_values.json").read_text())
    assert all(r == reference[k] for k, r in d.items())
    diagnostics(df)
    comparison(d, resets())
    rows = []
    for p in (0, 12, 16):
        rate = [d[f"completion_{v}_{p}"]["mean"] for v in VIEWS]
        rows.append([str(p or "Learned"), *[f"{a:.2f}" for a in rate], show(d[f"P2_Pbit_{p}"])])
    table(5, r"Brake & \pA{} & Pbit & \pB{} & P2 minus Pbit", rows)
    table(6, r"Seed & \pA{} (\%) & Pbit (\%) & \pB{} (\%) & P2 minus Pbit", [row[:5] for row in seeds])
    for row in scores:
        row[1] = {"pursuit":"Centre", "lookahead":"Preview"}.get(row[1], row[1])
    table(7, r"Brake & Controller & Finish (\%) & Speed (m/s) & Loss 60 (s) & Loss 30 (s)", scores)


if __name__ == "__main__":
    rebuild()
