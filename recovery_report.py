"""Rebuild paired recovery, benchmark and retrospective analyses from saved evaluations."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from recovery import PLAN, GRID, ORIGINAL, VIEWS, layouts, checksums, stem, selected, select
from report import crossed
from sign_eval import SEEDS, verified, config
from ski import RAW, digest
from slalom import course
from training import completed

OUT = Path("work/rebuilt")


def read(stage, view, seed):
    name = completed(stem(stage,view,seed))
    c = config(name)
    s = c["settings"]
    path = RAW/(name+".csv")
    assert s["raw_sha256"] == digest(path) and c["seed"] == seed
    assert (s["experiment"],s["regime"],s["steps"],s["learning"]) == (stage,view,0,False)
    assert s["test_schedule"] == PLAN and s["checksums"] == checksums()
    if view in VIEWS:
        assert s["model"] == verified(view,seed,model=False)
        assert s["policy"] == config(s["model"])["settings"]
    if "path_sha256" in s:
        assert s["path_sha256"] == digest(RAW/(name+"_path.csv"))
    d = pd.read_csv(path)
    ids = layouts(stage)
    if stage == "recovery":
        keys = ["layout","pace","extra","reverse"]
        groups = [ids,PLAN["targets"],[0,PLAN["extra_m"]],[0,1]]
        assert (d.passed.between(0,2)).all() and ((d.passed==2)==(d.reason=="pair")).all()
        assert d.t.notna().equals(d.passed>0)
    else:
        keys = ["layout","rule"]
        if stage == "validation":
            groups = [ids,range(len(GRID))]
            assert select(d.itertuples(index=False,name=None)) == s["selected"]
        else:
            assert selected() == (s["selected"],s["validation_sha256"])
            groups = [ids,[-1] if view=="Pbit" else sorted({ORIGINAL,s["selected"]})]
        assert list(GRID[s["selected"]]) == s["gains"]
        assert ((d.finish==1)==(d.reason=="finish")).all() and ((d.finish==1)==(d.gates==10)).all()
    assert pd.MultiIndex.from_frame(d[keys]).equals(pd.MultiIndex.from_product(groups))
    return d.assign(seed=seed), c["seconds"]


def load(stage, view):
    runs = [read(stage,view,i) for i in (SEEDS if view in VIEWS else [0])]
    return pd.concat([d for d,_ in runs],ignore_index=True), sum(t for _,t in runs)


def matrix(d, field):
    return d.pivot(index="seed",columns="layout",values=field).to_numpy(dtype=float)


def interval(x):
    lo, hi = crossed(x)
    return [float(x.mean()),float(lo),float(hi)]


def show(x):
    m,lo,hi = x
    return f"{m:.2f} [{lo:.2f}, {hi:.2f}]".replace("-","−")


def table(name, header, rows):
    align = "l"+"r"*(len(rows[0])-1)
    body = "\n".join(" & ".join(row)+r" \\" for row in rows)
    text = r"{\tstyle\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}"+align+r"@{}}"+"\n"
    text += "\\toprule\n" + header + r" \\" + "\n\\midrule\n" + body + "\n\\bottomrule\n\\end{tabular*}}\n"
    (OUT/(name+".tex")).write_text(text)


def recovery():
    results, rows, effects = {}, [], []
    controls = {}
    gates = np.asarray([course(j,PLAN["bank"]) for j in layouts("recovery")])
    sign = np.sign(gates[:,1,0]-gates[:,0,0])
    for view in VIEWS:
        d, seconds = load("recovery",view)
        results[view] = dict(seconds=seconds, n=len(d), first_failures=int((d.passed==0).sum()))
        cols = ["t","x","y","u","v"]
        for field, names in [("extra",cols),("reverse",cols+["passed","reason"])]:
            if field == "reverse" and view!="P1":
                continue
            a = d[d[field]==0][names].reset_index(drop=True)
            b = d[d[field]!=0][names].reset_index(drop=True)
            assert a.equals(b)
        for p in PLAN["targets"]:
            cells, velocity = [], []
            for extra in [0,PLAN["extra_m"]]:
                for reverse in [0,1]:
                    sub = d[(d.pace==p)&(d.extra==extra)&(d.reverse==reverse)]
                    cells.append(100.*(matrix(sub,"passed")==2))
                    velocity.append(sign*matrix(sub,"u"))
            a,b,c,e = cells
            x = (a-b)-(c-e)
            key = f"{view}_{p}"
            results[key] = dict(rates=[float(k.mean()) for k in cells], short=interval(a-b), long=interval(c-e),
                                contrast=interval(x), velocities=[float(np.nanmean(k)) for k in velocity[:2]],
                                positive=int((x.mean(1)>0).sum()))
            if np.isfinite(velocity).all():
                results[key]["velocity_contrast"] = interval(velocity[0]-velocity[1])
            rows.append([view,str(p),*[f"{k.mean():.2f}" for k in cells],show(results[key]["contrast"])])
            for i,seed in enumerate(SEEDS):
                effects.append([view,p,seed,*[k[i].mean() for k in cells],x[i].mean()])
            if view=="P1":
                controls[p] = a
            else:
                results[key]["true_minus_P1_short"] = interval(a-controls[p])
                results[key]["P1_minus_false_short"] = interval(controls[p]-b)
                if p==12:
                    slow = x
                else:
                    results["target_change"] = interval(x-slow)
    pd.DataFrame(effects,columns=["view","pace","seed","short_true","short_false","long_true","long_false",
                                  "contrast"]).to_csv(OUT/"recovery_seeds.csv",index=False)
    table("recovery", "View & Target & Short, true & Short, reversed & Long, true & Long, reversed & Difference (pp)",rows)
    return results


def benchmark():
    val, t = load("validation","grid")
    ref, u = load("benchmark","rule")
    bit, v = load("benchmark","Pbit")
    best = selected()[0]
    scores = val.assign(loss=np.where(val.finish,val.seconds,60.)).groupby("rule").agg(
        passes=("finish","sum"), loss=("loss","mean"))
    scores[["shift","position","velocity"]] = GRID
    scores.to_csv(OUT/"grid.csv",float_format="%.8f")
    totals = dict(seconds=t+u+v,n=len(val)+len(ref)+len(bit),selected=best,gains=GRID[best],
                  tied=int((scores.passes==scores.passes.max()).sum()), validation=int(scores.passes.max()))
    rows, values = [], []
    for label, d in [("Original",ref[ref.rule==ORIGINAL]), ("Selected",ref[ref.rule==best]), ("Pbit",bit)]:
        a = matrix(d,"finish")
        x = [100*a,matrix(d,"vy"),*[np.where(a,matrix(d,"seconds"),k) for k in (30,60)]]
        totals[label] = [float(y.mean()) for y in x]
        rows.append([label,*[f"{y.mean():.2f}" for y in x]])
        values.append(x)
    for i,j,name in [(2,1,"policy_rule"),(1,0,"selected_original")]:
        totals[name] = [interval(a-b) for a,b in zip(values[i],values[j])]
    rates = values[2][0].mean(1)
    totals["Pbit_by_seed"] = dict(zip(map(str,SEEDS),rates.tolist()))
    totals["rule_wins"] = int((rates < totals["Selected"][0]).sum())
    rows.append(["Pbit minus selected", *map(show,totals["policy_rule"])])
    table("benchmark",r"Steering & Finish (\%) & Downhill (m/s) & Loss, 30 s & Loss, 60 s", rows)
    return totals


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True,parents=True)
    data = {"recovery":recovery(), "benchmark":benchmark()}
    (OUT/"recovery.json").write_text(json.dumps(data,indent=2)+"\n")
    print("Paired exits, P1 controls and the validation choice verified.")
