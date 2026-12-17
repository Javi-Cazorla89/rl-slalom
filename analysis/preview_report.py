"""The observation diagram, paired completion table and training-seed checks from the fresh runs."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from replication.charts import plot, line, dot, label
from sign_report import show
from slalom import course

OUT = Path("work/rebuilt")


def views(layout):
    """First two gates of a recorded course. The skier looks up the page, with positive x to the right."""
    (x, y, w), (a, b, r) = course(layout, "rhythm")[:2]
    s = plot()

    def gate(cx, cy, width, colour):
        line(s, [(cx-width, cy), (cx+width, cy)], colour+"!50,line width=3pt")
        for u in (cx-width, cx+width):
            line(s, [(u, cy-4), (u, cy+4)], colour+",line width=1.5pt")

    for i, title in enumerate(["Current gate", "Direction", "Full preview"]):
        c = 170*i
        label(s, c, 145, rf"\textbf{{{chr(65+i)}\quad {title}}}", r"font=\fontsize{11}{12}\selectfont")
        if i:
            line(s, [(c-85, 0), (c-85, 150)], "gridcol,line width=.6pt")
        u, v = c-24, 10
        gx, gy = u+9*x, v+2.55*y
        hx, hy = u+9*a, v+2.55*b
        dot(s, u, v, "ink", 3)
        line(s, [(u, v+4), (u, v+29)], "ink,->,line width=1pt")
        label(s, u+6, v, "Skier", "anchor=west")
        gate(gx, gy, 9*w, "teal")
        label(s, gx-9*w-5, gy, "Gate 1", "teal,anchor=east")
        if i == 0:
            label(s, c, hy, r"\emph{No information on gate 2}", "muted")
        elif i == 1:
            side = 18*np.sign(a-x)
            line(s, [(c-side, hy), (c+side, hy)], "blueA,->,line width=1.8pt")
            label(s, c, hy+12, "Right" if a > x else "Left", "blueA")
        else:
            gate(hx, hy, 9*r, "blueA")
            label(s, hx, hy+12, rf"Gate 2 ({2*r:.2f} m wide)", "blueA")
            line(s, [(gx, gy+5), (gx, hy), (hx-9*r-3, hy)], "muted,densely dotted")
            label(s, gx-3, (gy+hy)/2, f"{b-y:.2f} m", "muted,anchor=east")
            line(s, [(gx, gy+13), (hx, gy+13)], "blueA,->,line width=.85pt")
            label(s, (gx+hx)/2, gy+21, f"{a-x:+.2f} m", "blueA")
    (OUT / "views.tex").write_text("\n".join(s+[r"\end{tikzpicture}"])+"\n")


def completion(d):
    """Show the two automatic brake targets together and retain all conditions in the supplement."""
    changed = json.loads((OUT / "sensitivity.json").read_text())
    pairs = pd.read_csv(OUT / "fixed_contrasts.csv", index_col="contrast")
    rows = [r"{\tstyle\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrr@{}}", r"\toprule",
            r"View or difference & Learned brake & Target 12 m/s & Target 16 m/s & Change, 16 minus 12 \\",
            r"\midrule"]
    targets = [r"{\tstyle\fontsize{10.5}{12.5}\selectfont\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrr@{}}",
               r"\toprule", r"Completion (\%) & Target 12 m/s & Target 16 m/s \\", r"\midrule"]
    for key, name in [("P1", "Current"), ("Pbit", "Direction"), ("P2", "Full"),
                      ("P2_Pbit", "Full minus direction"), ("Pbit_P1", "Direction minus current"),
                      ("P2_P1", "Full minus current")]:
        if key == "P2_Pbit":
            rows.append(r"\midrule")
            targets += [r"\midrule", r"Paired difference (pp) & & \\[-1pt]"]
        if "_" in key:
            effect = pairs.loc["pace_"+key]
            prefix = key
        else:
            effect = changed[key+"_change"]
            prefix = "completion_"+key
        scores = [show(d[f"{prefix}_{p}"]) for p in (0, 12, 16)]
        if key == "P2_Pbit":
            scores[2] = r"\textbf{" + scores[2] + "}"
        rows.append(" & ".join([name, *scores, show(effect)]).replace("-", "−") + r" \\")
        targets.append(" & ".join([name, *scores[1:]]).replace("-", "−") + r" \\")
    for title, table in [("completion", rows), ("targets", targets)]:
        (OUT / f"{title}.tex").write_text("\n".join(table+[r"\bottomrule", r"\end{tabular*}\par}"])+"\n")


def reliability():
    """Use the same 240 layouts for every row, including the current-gate baseline."""
    curve = pd.read_csv(OUT / "cue_curve.csv")
    pairs = pd.read_csv(OUT / "fixed_contrasts.csv", index_col="contrast")
    fast = curve[curve.pace == 16]
    base = fast[fast.view == "P1"].iloc[0]
    cue = fast[fast.view == "Pbit"].set_index("reliability")
    rows = [r"{\tstyle\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrr@{}}", r"\toprule",
            r"Direction cue & Completion (\%) & Difference from no cue (pp) \\", r"\midrule",
            f"No cue & {show(base)}" + r" & — \\"]
    for level in (100, 90):
        score = cue.loc[level]
        gain = pairs.loc[f"gain_16_{level}"]
        assert np.isclose(score["mean"]-base["mean"], gain["mean"])
        rows.append(rf"{level}\% correct & {show(score)} & {show(gain)} \\".replace("-", "−"))
    (OUT / "cue_test.tex").write_text("\n".join(rows+[r"\bottomrule", r"\end{tabular*}\par}"])+"\n")


def direction(gain, order, d):
    """Within each training pair, mark the direction advantage at the two brake targets."""
    s = plot()
    for t in range(-100, 101, 50):
        line(s, [(t*.84, -7), (t*.84, 225)], "ink" if t == 0 else "gridcol")
        label(s, t*.84, -15, str(t).replace("-", "−"))
    for j, seed in enumerate(order):
        y = 10.5*j+14
        a, b = .84*gain.loc[seed, [12, 16]]
        label(s, -91, y, seed, "anchor=east")
        line(s, [(a, y), (b, y)], "muted,line width=.75pt")
        s.append(rf"\draw[orangeB,fill=white,line width=1pt] ({a:.3f},{y}) circle (2.1pt);")
        dot(s, b, y, "blueA", 2.3)
    label(s, -91, 0, r"\textbf{Mean}", "anchor=east")
    for p, colour, y in [(12, "orangeB", -2), (16, "blueA", 2)]:
        r = d[f"Pbit_P1_{p}"]
        m, lo, hi = .84*np.asarray([r["mean"], r["low"], r["high"]])
        line(s, [(lo, y), (hi, y)], colour+",line width=1.5pt")
        dot(s, m, y, colour, 2.3)
    label(s, 0, -28, "Direction minus current completion (pp)")
    (OUT / "direction.tex").write_text("\n".join(s+[r"\end{tikzpicture}"])+"\n")


def rebuild():
    d = json.loads(Path("tables/sign_values.json").read_text())
    df = pd.read_csv(OUT / "outcomes.csv")
    df = df[df.view.isin(["P1", "Pbit", "P2"])]
    first = pd.read_csv("results/raw/sign_eval_P1_seed200.csv").layout
    views(int(first.iloc[0]))
    completion(d)
    reliability()
    f = df.pivot(index="seed", columns=["view", "pace"], values="finish")
    gain = (f.Pbit-f.P1)*100/first.nunique()
    for p in (12, 16):
        r = d[f"Pbit_P1_{p}"]
        assert np.isclose(gain[p].mean(), r["mean"])
    order = (f.P2[16]-f.Pbit[16]).sort_values(kind="stable").index
    direction(gain, order, d)
    checks = pd.DataFrame(index=gain.index)
    for p in (12, 16):
        checks[f"current_finishes_{p}"] = f.P1[p]
        checks[f"direction_finishes_{p}"] = f.Pbit[p]
        checks[f"gain_{p}"] = gain[p]
        checks[f"without_{p}"] = (gain[p].sum()-gain[p])/(len(gain)-1)
    checks["change"] = gain[16]-gain[12]
    checks["without_change"] = checks.without_16-checks.without_12
    checks.to_csv(OUT / "direction_seeds.csv")


if __name__ == "__main__":
    rebuild()
