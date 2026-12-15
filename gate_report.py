"""Retrospective gate counts, cue errors and per-seed contrasts for the direction cohort."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from recovery_report import OUT, table
from training import completed
from sign_eval import config, SEEDS
from ski import digest
from report import crossed
from reach_report import weights, ratio
from slalom import course


def cue_contrasts(t, e, gate, miss, short):
    """Resample all 93 layouts with the same seeds for both gap groups and paired runs."""
    lost = (t==10) & (e<10)
    gained = (e==10) & (t<10)
    direct = lost & (e==gate) & miss
    net = 100.*(lost.astype(int)-gained.astype(int))
    samples = []
    rng = np.random.default_rng(0)
    n,m = t.shape
    for _ in range(100):
        r = rng.integers(n,size=(100,n))
        c = rng.integers(m,size=(100,m))
        i = r[:,:,None], c[:,None,:]
        frac = 100.*direct[i].sum((1,2))/lost[i].sum((1,2))
        d = net[i].mean(1)
        s = short[c]
        gap = (d*s).sum(1)/s.sum(1) - (d*~s).sum(1)/(~s).sum(1)
        samples.extend(zip(frac,gap))
    assert np.isfinite(samples).all()
    lo, hi = np.percentile(samples,[2.5,97.5],axis=0)
    gap = net[:,short].mean()-net[:,~short].mean()
    return dict(lost=str(lost.sum()), gained=str(gained.sum()), direct=str(direct.sum()),
                percent=f"{100*direct.sum()/lost.sum():.1f}", lower=f"{lo[0]:.1f}", upper=f"{hi[0]:.1f}",
                gap=f"{gap:.2f} [{lo[1]:.2f}, {hi[1]:.2f}]")


def read(stage, view):
    """The original matched evaluation rows, with their training seeds attached."""
    rows = []
    for i in SEEDS:
        name = completed(f"{stage}_{view}_seed{i}")
        path = Path("results/raw",name+".csv")
        assert digest(path) == config(name)["settings"]["raw_sha256"]
        rows.append(pd.read_csv(path).assign(seed=i))
    return pd.concat(rows, ignore_index=True)


def scores(df, p, field="gates"):
    """Seeds by layouts with learned braking coded as zero."""
    d = df.loc[df.pace == p].pivot(index="seed", columns="layout", values=field)
    first = 750000 if d.shape[1] == 400 else 760000
    assert list(d.index) == list(SEEDS) and list(d.columns) == list(range(first, first + d.shape[1]))
    assert d.shape[1] in (400, 240) and d.notna().all().all()
    return d.to_numpy()


def extra(view):
    d = read("fixed_shape", view)
    base = d[d.condition == "base"].rename(columns={"target": "pace"})
    d = read("fixed_value", view)
    return pd.concat([base, d[d.condition == "rhythm"].assign(pace=0)])


def group_differences(a, b):
    """Percentage points per start saved by Pbit relative to P1 at each first failure location."""
    assert np.min(a) >= 1 and np.min(b) >= 1
    short = [1, 2, 4, 5, 7, 8]             # gate count before a short gap on rhythm courses
    long = [3, 6, 9]
    d = [100. * (np.isin(a, group).astype(int) - np.isin(b, group).astype(int))
         for group in (short, long, range(1, 10))]
    assert np.array_equal(d[0] + d[1], d[2])
    return d


def interval(x, precision=2):
    lo, hi = crossed(x)
    return f"{x.mean():+.{precision}f} [{lo:.{precision}f}, {hi:.{precision}f}]".replace("-", "−")


def panel(x, y):
    """Pointwise paired differences in first failures per 100 starts at 16 m/s."""
    w = weights()
    art = [r"\begin{tikzpicture}[x=1pt,y=1pt,every node/.style={font=\small,inner sep=1pt}]"]
    for k in (-5, 0, 5, 10):
        line = "ink" if k == 0 else "gridcol"
        art.append(rf"\draw[{line}] (25,{5.5*k}) -- (471,{5.5*k});")
        art.append(rf"\node[anchor=east] at (21,{5.5*k}) {{{str(k).replace('-', '−')}}};")
    for j in range(1, 10):
        d = 100.*((x == j).astype(int) - (y == j).astype(int))
        m, draws = ratio(d, np.ones_like(d), w)
        l, h = np.percentile(draws, [2.5, 97.5])

        t = 48 + (j-1)*50
        col = "blueA" if j % 3 else "orangeB"
        art += [rf"\draw[{col},line width=1.35pt] ({t},{5.5*l}) -- ({t},{5.5*h});",
                rf"\draw[{col}] ({t-4},{5.5*l}) -- ({t+4},{5.5*l}) ({t-4},{5.5*h}) -- ({t+4},{5.5*h});",
                rf"\fill[{col}] ({t},{5.5*m}) circle (3pt);",
                rf"\node at ({t},-38) {{\textbf{{{j+1}}}}};",
                rf"\node[{col}] at ({t},-50) {{{'short' if j%3 else 'long'}}};"]
    return "\n".join(art + [r"\end{tikzpicture}"])


def seed_chart(d):
    """Pair every P2 actor with its Pbit counterpart before sorting the contrasts."""
    means = d.mean(1)
    lo, hi = crossed(d)
    art = [r"\begin{tikzpicture}[x=1pt,y=1pt,every node/.style={inner sep=1pt,font=\fontsize{8.8}{10}\selectfont}]"]
    for t in range(-100,101,50):
        col = "ink" if t == 0 else "gridcol"
        art.append(rf"\draw[{col}] ({t*.84},-7) -- ({t*.84},225);")
        art.append(rf"\node at ({t*.84},-15) {{{str(t).replace('-', '−')}}};")
    for j,k in enumerate(np.argsort(means,kind="stable")):
        y = 10.5*j+14
        x = .84*means[k]
        col = "orangeB" if x < 0 else "blueA"
        art += [rf"\node[anchor=east] at (-91,{y}) {{{SEEDS[k]}}};",
                rf"\draw[{col},line width=.95pt] (0,{y}) -- ({x},{y});",
                rf"\fill[{col}] ({x},{y}) circle (2pt);"]
    art += [r"\node[anchor=east] at (-91,0) {\textbf{Mean}};",
            rf"\draw[ink,line width=1.6pt] ({lo*.84},0) -- ({hi*.84},0);",
            rf"\fill[ink] ({means.mean()*.84},0) circle (2.6pt);",
            r"\node at (0,-28) {P2 minus Pbit completion (pp)};"]
    return "\n".join(art+[r"\end{tikzpicture}"])


def paths():
    """Both course twins at the first saved seed and layout, with uniform physical scale."""
    d = pd.read_csv("results/raw/"+completed("recovery_Pbit_seed200")+"_path.csv")
    g = course(int(d.layout.iloc[0]),"rhythm")
    art = [r"\begin{tikzpicture}[x=1pt,y=1pt,line cap=round,line join=round,every node/.style={inner sep=1pt,font=\small}]"]
    for j,extra in enumerate([0,7]):
        o = j*250
        title = "A  Original gap" if not j else "B  Seven metres added"
        gap = g[1][1]+extra-g[0][1]
        art += [rf"\node[anchor=west] at ({o},25) {{\textbf{{{title}}}}};",
                rf"\node[anchor=east] at ({o+224},25) {{{gap:.2f} m}};",
                rf"\fill[blueA!4] ({o},-61) rectangle ({o+224},14);"]
        for i,(x,y,w) in enumerate(g[:2]):
            t = o+6+5*(y+i*extra)
            art.append(rf"\draw[gridcol,densely dotted] ({t},-61) -- ({t},14);")
            art.append(rf"\draw[teal,line width=.9pt] ({t},{5*(x-w)}) -- ({t},{5*(x+w)});")
            for h in (x-w,x+w):
                art.append(rf"\fill[teal] ({t},{5*h}) circle (1.85pt);")
            art.append(rf"\node[teal] at ({t},-70) {{Gate {i+1}}};")
        for rev in (0,1):
            b = d[(d.extra==extra)&(d.reverse==rev)]
            col = "orangeB,dashed" if rev else "blueA"
            points = " -- ".join(f"({o+6+5*v.y:.3f},{5*v.x:.3f})" for v in b.itertuples())
            art.append(rf"\draw[{col},line width=1.3pt] {points};")
            if b.passed.iloc[-1]<2:
                x,y = o+6+5*b.y.iloc[-1], 5*b.x.iloc[-1]
                art.append(rf"\draw[orangeB,thick] ({x-2},{y-2}) -- ++(4,4) ({x-2},{y+2}) -- ++(4,-4);")
        art += [rf"\fill[ink] ({o+6},0) circle (1.8pt);",
                rf"\draw[muted,->] ({o+8},-47) -- ({o+40},-47);",
                rf"\node[muted,anchor=west] at ({o+7},-55) {{Downhill}};"]
    art += [r"\draw[blueA,thick] (100,-88)--(122,-88); \node[anchor=west] at (127,-88) {True cue};",
            r"\draw[orangeB,dashed,thick] (200,-88)--(222,-88); \node[anchor=west] at (227,-88) {Reversed cue};",
            r"\draw[ink] (332,-86)--(357,-86); \node[anchor=west] at (362,-86) {5 m};"]
    return "\n".join(art+[r"\end{tikzpicture}"])


def summarise_gates():
    main = [read("sign_eval", v) for v in ("P1","Pbit","P2")]
    second = [extra(v) for v in ("P1","Pbit")]
    for df in [*main[:2], *second]:
        assert set(df[df.pace.isin([12,16])].reason) == {"finish","miss"}
    rows, example = [], []
    for a, b in [main[:2], second]:
        for p in (12,16):
            x,y = scores(a,p),scores(b,p)
            diff = group_differences(x,y)
            row = [str(x.shape[1]), str(p)] + [interval(d) for d in diff]
            rows.append(" & ".join(row) + r" \\")

        example.append(" & ".join([str(y.shape[1])] + [f"{100*scores(b,p,'finish')[2].mean():.2f}"
                                                        for p in (0,12,16)]) + r" \\")
    x,y,z = [scores(d,16) for d in main]
    assert np.min(y) >= 1 and np.min(x) >= 1 and SEEDS[2] == 202
    assert np.array_equal(z==10, scores(main[2],16,"finish").astype(bool))
    g = np.asarray([course(j,'rhythm') for j in range(750000,750400)])
    sign = np.sign(g[:,1,0]-g[:,0,0])
    a,b = [read("reach",v) for v in ("P1","Pbit")]
    def change(p):
        return sign*(scores(b,p,'u')-scores(a,p,'u'))

    data = {"rows":"\n".join(rows), "example":"\n".join(example),
            "gate2":interval(100.*((x==1).astype(int)-(y==1).astype(int)), 3),
            "later":interval(100.*((x>1).astype(int)*(x<10)-(y>1).astype(int)*(y<10))),
            "vel":interval(change(16)-change(12)), "early":f"{(z==0).sum():,}",
            "deficit":f"{(y==10).sum()-(z==10).sum():,}", "seeds":str((z==0).any(1).sum()),
            "primary":interval(100.*((z==10).astype(int)-(y==10).astype(int)))}


    # In a run with one wrong preview, the gate it describes follows the current gate.
    plan_path = Path("frozen_design.json")
    plan = json.loads(plan_path.read_text())
    assert plan["first"] == 760000 and plan["count"] == 240
    turns = np.asarray([np.random.default_rng(s + plan['noise_offset']).random(9) >= .9 for s in range(760000,760240)])
    one = turns.sum(1) == 1
    gate = turns[one].argmax(1) + 1          # gates already cleared if the described gate is missed
    short = gate % 3 != 0
    err = read("fixed_noise","Pbit")
    err = err[err.condition==90].rename(columns={"target":"pace"})
    assert set(err.reason) <= {"finish","miss","boundary"}
    noise_rows = []
    for pace in (12,16):
        t = scores(second[1],pace)
        e = scores(err,pace)
        zero = turns.sum(1) == 0
        assert np.array_equal(t[:,zero],e[:,zero])
        t,e = t[:,one], e[:,one]
        loss = 100.*((t==10).astype(int)-(e==10).astype(int))
        miss = scores(err, pace, "reason")[:,one]=="miss"
        where = 100.*(((e==gate)&miss).astype(int)-(t==gate).astype(int))
        row = [str(pace), interval(loss), interval(where), interval(loss[:,short]), interval(loss[:,~short])]
        noise_rows.append(" & ".join(row) + r" \\")

    data.update(cue_contrasts(t, e, gate, miss, short))

    wins = scores(main[1],12,'finish').sum(1) > scores(main[1],0,'finish').sum(1)
    data.update(noise="\n".join(noise_rows), one=str(one.sum()), near=str(short.sum()), far=str((~short).sum()),
                opportunities=f"{t.size:,}", net=str(int(loss.sum()/100)), ongate=str(int(where.sum()/100)),
                truthful=str((t==gate).sum()), false=str(((e==gate)&miss).sum()), wins=str(wins.sum()))


    OUT.mkdir(exist_ok=True,parents=True)
    (OUT/"first_misses.tex").write_text(panel(x,y)+"\n")
    (OUT/"primary_pairs.tex").write_text(seed_chart(100.*((z==10).astype(int)-(y==10).astype(int)))+"\n")
    (OUT/"twins.tex").write_text(paths()+"\n")
    (OUT/"gate_checks.json").write_text(json.dumps(data,indent=2)+"\n")
    for k,title,source in [
            ("gap_counts","Courses & Target & Short (pp) & Long (pp) & Finish gain (pp)",rows),
            ("single_error","Target & Finish loss & Extra misses at cue & Short loss & Long loss",noise_rows),
            ("brake_example","Courses & Learned & 12 m/s & 16 m/s",example)]:
        table(k,title,[line.split("\\")[0].strip().split(" & ") for line in source])


if __name__ == "__main__":
    summarise_gates()
