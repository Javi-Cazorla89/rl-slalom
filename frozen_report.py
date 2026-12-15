"""Rebuild the post-study comparisons from fixed policies and matching test layouts."""
import json

import numpy as np
import pandas as pd

from frozen import PLAN, LAYOUTS, AXES, STAGES, FIELDS, EXTRA, error_draws, checksums, jobs, settings, stem
from sign_eval import VIEWS, SEEDS, STARTS, config, verified
from sign_report import interval, read, show, PAIRS
from sign_checks import OUT, table, sensitivity
from replication.charts import plot, line, dot, label
from ski import RAW, digest
from training import completed

TARGETS = PLAN["targets"]
LEVELS = PLAN["reliability"]


def check_rows(stage, d):
    targets = [0] if stage == "value" else TARGETS
    expected = [(i + (PLAN["standard_offset"] if c == "standard" else 0), c, p)
                for i in LAYOUTS for c in settings(stage) for p in targets]
    if list(d.columns) != FIELDS + (EXTRA if stage == "value" else []) or list(zip(d.layout,d.condition,d.target)) != expected:
        raise ValueError("Unmatched layouts or conditions")
    if (not np.isfinite(d.drop(columns=["condition","reason"])).all().all()
            or not d.reason.isin(["finish","miss","boundary","deadline"]).all()
            or not (d.finish == d.reason.eq("finish")).all() or not (d.finish == d.gates.eq(10)).all()
            or not d.gates.between(0,10).all() or not d.steps.between(1,300).all()
            or not d.seconds.between(.1*(d.steps-1)-1e-10,.1*d.steps+1e-10).all()
            or not d.brake.between(0,1).all()):
        raise ValueError("Invalid descent")
    if stage == "value" and not all(d[f].between(0,d.steps).all() for f in EXTRA[:2]):
        raise ValueError("Invalid saturation count")


def load(stage, view, seed):
    name = completed(stem(stage, view, seed))
    if not name:
        raise ValueError(f"Missing test for {stage} {view} {seed}")
    c = config(name)
    s = c["settings"]
    path = RAW / (name + ".csv")
    model = verified(view,seed,False) if view in VIEWS else None
    if (s["experiment"] != stage or s["regime"] != view or c["seed"] != seed or s["model"] != model
            or s["policy"] != (config(model)["settings"] if model else None) or s["learning"] or s["steps"]
            or s["checksums"] != checksums() or digest(path) != s["raw_sha256"] or s["test_schedule"] != PLAN
            or not s["deterministic"] or s["speed"] != 14 or s["grip"] != 13):
        raise ValueError("Evaluation mismatch " + name)
    d = pd.read_csv(path, dtype={"condition":str})
    check_rows(stage, d)
    if stage == "value":
        d = d.assign(steer_pct=100*d.steer_limit/d.steps, brake_pct=100*d.brake_limit/d.steps,
                     disagreement=abs(d.q1-d.q2), error=d.q1-d.discounted, error2=d.q2-d.discounted,
                     mae=abs(d.q1-d.discounted), mae2=abs(d.q2-d.discounted))
    return d.assign(stage=stage, view=view, seed=seed, completion=100*d.finish)


def matrix(d, layouts, seeds, field="completion"):
    x = d.pivot(index="seed", columns="layout", values=field)
    if list(x.columns) != list(layouts) or list(x.index) != list(seeds) or x.isna().any().any():
        raise ValueError("Incomplete paired sample")
    return x.to_numpy(dtype=float)


def comparisons(data):
    scores = {}
    for key, d in data.groupby(["stage","condition","view","target"]):
        stage, c, v, p = key
        layouts = [i + PLAN["standard_offset"] for i in LAYOUTS] if c == "standard" else LAYOUTS
        scores[key] = matrix(d, layouts, SEEDS if v in VIEWS else [0])
    def complete(v, p, c="base", stage="shape"):
        return scores[stage,c,v,p]

    records = {}
    def add(name, x):
        records[name] = {**interval(x), **sensitivity(x)}

    old = {}
    for v in VIEWS:
        d = pd.concat([read(v,i) for i in SEEDS])
        for p in TARGETS:
            old[v,p] = matrix(d[d.pace == p], STARTS, SEEDS)
    for a,b in PAIRS:
        add(f"pace_{a}_{b}", (old[a,16]-old[b,16]) - (old[a,12]-old[b,12]))

    loss, rows = {}, []
    for p in TARGETS:
        ref = complete("Pbit",p)
        for level in LEVELS:
            x = ref if level == 100 else complete("Pbit",p,str(level),"noise")
            add(f"gain_{p}_{level}", x-complete("P1",p))
            loss[p,level] = ref - x
            add(f"loss_{p}_{level}", loss[p,level])
            rows.append([str(p), str(level), f"{x.mean():.2f}", show(records[f"gain_{p}_{level}"]),
                         show(records[f"loss_{p}_{level}"]) if level != 100 else "—"])
    add("loss_change", loss[16,90]-loss[12,90])
    # Count the errors scheduled before each start, including turns the actor never reaches.
    counts = np.asarray([(error_draws(i) >= .9).sum() for i in LAYOUTS])
    if not np.all(loss[16,90][:,counts==0] == 0) or not np.all(loss[12,90][:,counts==0] == 0):
        raise ValueError("A correct cue changed the outcome")
    for k in np.unique(counts):
        for p in TARGETS:
            name = f"scheduled_{p}_{k}"
            add(name, loss[p,90][:,counts==k])
            records[name]["layouts"] = int((counts==k).sum())
    table(8, r"Target & Correct (\%) & Pbit (\%) & Pbit minus P1 (pp) & Loss from cue errors (pp)", rows)

    physical, cue = [], []
    for p in TARGETS:
        for a in AXES:
            lo, hi = a+"_low", a+"_high"
            def gap(c):
                return complete("P2",p,c) - complete("Pbit",p,c)
            key = f"spread_{a}_{p}"
            add(key, gap(hi)-gap(lo))
            cells = []
            for v in ("Pbit","P2","lookahead"):
                cells.extend(f"{complete(v,p,c).mean():.2f}" for c in (lo,hi))
            physical.append([a.capitalize(), str(p), *cells, show(records[key])])
            add(f"high_{a}_{p}",gap(hi))
            extra = {}
            cells = []
            for level in ("base","high"):
                c = "base" if level == "base" else hi
                original = complete("P2",p,c)
                changed = complete("P2",p,a+"_"+level,"decoy")
                key = f"decoy_{a}_{level}_{p}"
                extra[level] = original-changed
                add(key, extra[level])
                cells.extend([f"{changed.mean():.2f}",show(records[key])])
            add(f"truth_change_{a}_{p}", extra["high"] - extra["base"])
            cue.append([a.capitalize(),str(p),*cells])
    table(9, "Axis & Target & Pbit L & Pbit H & P2 L & P2 H & Rule L & Rule H & Change in gap (pp)", physical)
    table(10, "Replaced cue & Target & Base (\\%) & Truth gain (pp) & High (\\%) & Truth gain (pp)", cue)

    native = data[data.stage == "value"]
    rows = []
    for c in ("standard","rhythm"):
        for v in VIEWS:
            d = native[(native.view == v) & (native.condition == c)]
            x = [d.completion.mean(),d.q1.mean(),d.q2.mean(),d.discounted.mean(),d.mae.mean(),d.disagreement.mean()]
            e = d.pivot(index="seed", columns="layout", values="error").to_numpy()
            key = f"q1_{v}_{c}"
            add(key, e)
            rows.append([c.capitalize(), v, *[f"{a:.2f}" for a in x], show(records[key])])
    table(11, r"Bank & View & Finish (\%) & Q\textsubscript{1} & Q\textsubscript{2} & Return & MAE & Disagreement & Q\textsubscript{1} error", rows)
    return records


def finish(s, name):
    (OUT / (name+".tex")).write_text("\n".join(s+[r"\end{tikzpicture}"])+"\n")


def reliability(d):
    s = plot()
    label(s, -24, 157, r"\textbf{A \quad Change in gain, 16 versus 12 m/s}", "ink,anchor=west")
    for j in range(-10,51,10):
        x = 56 + 2.8*j
        line(s, [(x,0),(x,134)], "gridcol,line width=.4pt" if j else "muted,line width=.7pt")
        label(s,x,-10,str(j).replace("-","−"),"muted")
    label(s,111,-25,"Change (percentage points)")
    for (a,b),y,c in zip([PAIRS[2],PAIRS[1],PAIRS[0]], [112,67,22],["ink","blueA","orangeB"]):
        r = d[f"pace_{a}_{b}"]
        label(s,20,y,a+" − "+b,"ink,anchor=east")
        line(s,[(56 + 2.8*r[k],y) for k in ("low","high")],c+",line width=1.2pt")
        dot(s,56 + 2.8*r["mean"],y,c,2.9)
        label(s,56 + 2.8*r["mean"],y+11,f'{r["mean"]:.2f}'.replace("-","−"),c)

    label(s,238,157,r"\textbf{B \quad Pbit minus P1 (percentage points)}","ink,anchor=west")
    for j in range(-100,51,25):
        y = (j+100)*.90
        line(s,[(262,y),(452,y)],"gridcol,line width=.4pt" if j else "muted,line width=.7pt")
        label(s,258,y,str(j).replace("-","−"),"muted,anchor=east")
    for j in LEVELS:
        label(s,262+1.9*j,-10,str(j),"muted")
    label(s,359,-25,r"Probability of a correct sign (\%)")
    for p,c,style,dx in [(12,"orangeB","dashed",270),(16,"blueA","solid",328)]:
        pts = []
        for j in LEVELS:
            r = d[f"gain_{p}_{j}"]
            x = 262 + 1.9*j
            line(s,[(x, (100+r[k])*.90) for k in ("low","high")],c+",line width=.95pt")
            pts.append((x, (100+r["mean"])*.90))
            dot(s,*pts[-1],c,2.2)
        line(s,pts,c+","+style+",line width=.95pt")
        line(s,[(dx,126),(dx+13,126)],c+","+style+",line width=1pt")
        label(s,dx+16,126,f"{p} m/s",c+",anchor=west")
    finish(s,"reliability")


def critics(means):
    s = plot()
    label(s, -24, 158, r"\textbf{A \quad Steering and braking on rhythm courses}", "ink,anchor=west")
    label(s, 227, 158, r"\textbf{B \quad First critic and realised return}", "ink,anchor=west")
    for j in range(0,101,25):
        x, y = 1.8*j, 1.34*j
        line(s, [(x,0),(x,134)], "gridcol,line width=.4pt")
        line(s, [(0,y),(180,y)], "gridcol,line width=.4pt")
        label(s,-4,y,str(j),"muted,anchor=east")
        label(s,x,-10,str(j),"muted")
    label(s,90,-26,r"Decisions at the steering limit (\%)")
    label(s,-29,67,r"Mean brake (\%)","ink,rotate=90")
    for j in range(-20,21,10):
        x,y = 268+4*(j+20), 3*(j+20)
        line(s,[(268,y),(448,y)],"gridcol,line width=.4pt")
        line(s,[(x,0),(x,135)],"gridcol,line width=.4pt")
        label(s,263,y,str(j).replace("-","−"),"muted,anchor=east")
        label(s,x,-10,str(j).replace("-","−"),"muted")
    line(s,[(268,0),(448,135)],"muted,dashed,line width=.6pt")
    label(s,358,-26,"Mean discounted return")
    label(s,236,68,"Mean entry prediction","ink,rotate=90")
    d = means.loc["value","rhythm",0,"P2"]
    offsets = {207:(-14,0),209:(0,10),212:(14,0),215:(0,11)}
    for seed, row in d.iterrows():
        c = "orangeB" if seed in offsets else "blueA"
        for k,(x,y) in enumerate([(1.8*row.steer_pct,134*row.brake),
                                  (268+4*(row.discounted+20),3*(row.q1+20))]):
            dot(s,x,y,c+",opacity=.84",2.5)
            if seed in offsets:
                dx,dy = offsets[seed] if k == 0 else {207:(12,0),209:(13,0),212:(-12,0),215:(0,11)}[seed]
                label(s,x+dx,y+dy,str(seed),c)
    finish(s,"critics")


def rebuild():
    OUT.mkdir(exist_ok=True, parents=True)
    data = pd.concat([load(stage,v,i) for stage in STAGES for v,i in jobs(stage)], ignore_index=True)
    by = ["stage","condition","target","view","seed"]
    fields = ["completion","gates","seconds","vy","brake","steer_pct","brake_pct","q1","q2","discounted",
              "error","error2","mae","mae2","disagreement"]
    g = data.groupby(by)
    means = g[fields].mean()
    means.join(g.reason.value_counts().unstack(fill_value=0)).to_csv(OUT / "fixed_seeds.csv")
    means.groupby(level=by[:-1]).mean().to_csv(OUT / "fixed_means.csv")
    d = comparisons(data)
    pd.DataFrame(d).T.rename_axis("contrast").to_csv(OUT / "fixed_contrasts.csv")
    runs = [config(completed(stem(s,v,i))) for s in STAGES for v,i in jobs(s)]
    counts = dict(records=len(runs), seconds=round(sum(c["seconds"] for c in runs),3), starts=len(data),
                  per_stage=data.stage.value_counts().to_dict())
    (OUT / "fixed_totals.json").write_text(json.dumps(counts, indent=2)+"\n")
    print(counts,flush=True)
    reliability(d)
    critics(means)


if __name__ == "__main__":
    rebuild()
