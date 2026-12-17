"""Verify the replay and test a first-exit warning against the original second-gate outcomes."""
import json

import numpy as np
import pandas as pd

from reach import EXIT, TRACE, PLAN, DESIGN, STARTS, stem, margin, checksums
from sign_eval import VIEWS, SEEDS, config, verified, members
from sign_report import read
from sign_checks import OUT
from ski import RAW, digest
from slalom import course
from training import completed


def recover(v, i):
    """Match one decision state per first crossing to the earlier score, retaining failed starts."""
    name = completed(stem(v,i))
    if not name:
        raise ValueError(f"Missing replay {v} {i}")
    c = config(name)
    s = c["settings"]
    model = verified(v,i,False)
    source = completed(f"sign_eval_{v}_seed{i}")
    path = RAW / (name+".csv")
    if (s["model"] != model or c["seed"] != i or s["regime"] != v or s["test_schedule"] != PLAN
            or s["steps"] or s["learning"] or s["policy"] != config(model)["settings"]
            or s["checksums"] != checksums() or s["source_run"] != source or s["raw_sha256"] != digest(path)
            or s["replayed_sha256"] != config(source)["settings"]["raw_sha256"]):
        raise ValueError("Mismatched replay " + name)
    original = read(v,i)
    d = pd.read_csv(path, dtype={k:float for k in EXIT[2:]} | {"layout":int,"pace":int})
    if (list(d.columns) != EXIT or not np.isfinite(d).all().all() or not (d.v>0).all()
            or not d.brake.between(0,1).all()
            or not original.loc[original.gates>0,EXIT[:2]].reset_index(drop=True).equals(d[EXIT[:2]])):
        raise ValueError("Incorrect exit states " + name)
    trace = None
    if v == "P2":
        p = RAW / (name + "_path.csv")
        trace = pd.read_csv(p)
        ref = original.iloc[0]
        if (digest(p) != s["path_sha256"] or list(trace.columns) != TRACE or len(trace) != ref.steps+1
                or trace.t.iloc[-1] != ref.seconds or trace.passed.iloc[-1] != ref.gates
                or not trace.t.is_monotonic_increasing or not np.isfinite(trace).all().all()):
            raise ValueError("Incorrect example path " + name)
    return original.rename(columns={"brake":"mean_brake"}).merge(d,on=EXIT[:2],how="left",validate="1:1"), trace, c["seconds"]


def calculate(d):
    gates = np.asarray([course(j,DESIGN["bank"])[:2] for j in STARTS])
    k = gates[d.layout.to_numpy()-STARTS[0]]
    ok = d.gates > 0
    if not ((d.y[ok]>=k[ok,0,1]) & (d.y[ok]<k[ok,1,1]) & (d.t[ok]<d.seconds[ok])).all():
        raise ValueError("Snapshot outside first gap")
    args = d.x, d.y, d.u, d.v, d.brake, k[:,1].T
    return d.assign(margin=margin(*args), stationary=margin(*args,drift=False),
                    signed=d.u*np.sign(k[:,1,0]-k[:,0,0]), failed=d.gates==1)


def weights():
    """Multiplicities for the paired seed and layout bootstrap, in the same order as report.crossed."""
    rng = np.random.default_rng(0)
    n,m = len(SEEDS),len(STARTS)
    rows, cols = [], []
    for _ in range(100):
        for a,k in [(rows,n),(cols,m)]:
            x = rng.integers(k,size=(100,k)) + np.arange(100)[:,None]*k
            a.append(np.bincount(x.ravel(),minlength=100*k).reshape(100,k))
    return np.vstack(rows).astype(float), np.vstack(cols).astype(float)


def ratio(num, den, w):
    """Pooled ratio and resampled ratios with both counts recalculated on each draw."""
    a,b = w
    def total(x):
        return np.einsum("ij,ij->i", a@x, b)
    top, bottom = total(num), total(den)
    samples = np.divide(top,bottom,out=np.full(len(top),np.nan),where=bottom>0)
    return num.sum()/den.sum() if den.sum() else np.nan, samples


def record(rows, key, r):
    m,x = r
    valid = np.isfinite(x)
    lo, hi = np.percentile(x[valid],[2.5,97.5]) if valid.any() else (np.nan,np.nan)
    rows.append([key,m,lo,hi,int(valid.sum())])


def difference(a,b):
    return a[0]-b[0], a[1]-b[1]


def summary(data):
    w = weights()
    scores, counts = [], []
    for p in DESIGN["brakes"]:
        paired = {}
        for v in VIEWS:
            g = data[(data.view==v) & (data.pace==p)].sort_values(["seed","layout"])
            def matrix(field):
                return g[field].to_numpy().reshape(len(SEEDS),len(STARTS))
            passed, failed = matrix("gates")>0, matrix("failed")
            flag = matrix("margin") < 0
            paired[v] = passed, flag, matrix("signed"), failed
            for field in ("margin","stationary"):
                bad = matrix(field)<0
                n, tp = bad.sum(), (bad & failed).sum()
                counts.append([v,p,field,int(passed.sum()),int(n),int(tp),int(n-tp),int(failed.sum()-tp),
                               int((passed & ~bad & ~failed).sum())])
                if v != "P1":
                    continue
                key = f"{field}_{p}"
                high = ratio(100*(failed & bad),bad,w)
                low = ratio(100*(failed & ~bad),passed & ~bad,w)
                record(scores,key+"_flagged",high)
                record(scores,key+"_unflagged",low)
                record(scores,key+"_difference",difference(high,low))
                record(scores,key+"_sensitivity",ratio(100*(failed & bad),failed,w))
        a,b = paired["P1"],paired["Pbit"]
        common = a[0] & b[0]
        for j,k,scale in [(1,"flag",100),(2,"velocity",1),(3,"failure",100)]:
            record(scores,f"{k}_{p}",ratio(np.where(common,scale*(b[j].astype(float)-a[j]),0),common,w))
            for v,z in [("P1",a),("Pbit",b)]:
                record(scores,f"{k}_{p}_{v}",ratio(np.where(common,scale*z[j],0),common,w))
    df = pd.DataFrame(counts,columns=["view","pace","prediction","crossings","flags","tp","fp","fn","tn"])
    df.to_csv(OUT/"reach_counts.csv",index=False)
    r = pd.DataFrame(scores,columns=["contrast","mean","low","high","valid_draws"]).set_index("contrast")
    r.to_csv(OUT/"reach_estimates.csv",float_format="%.8f")
    return df,r


def report():
    OUT.mkdir(exist_ok=True,parents=True)
    records, paths, times = [], {}, []
    for v,i in members():
        d, trace, seconds = recover(v,i)
        records.append(d)
        times.append(seconds)
        if trace is not None:
            paths[i] = trace
    data = calculate(pd.concat(records,ignore_index=True))
    counts, estimates = summary(data)
    x = data.groupby(["view","pace","seed"])
    x.agg(crossings=("t","count"),failures=("failed","sum"),signed=("signed","mean"),
          flags=("margin",lambda m:int((m<0).sum()))).to_csv(OUT/"reach_seeds.csv",float_format="%.8f")
    info = dict(files=len(records),replays=len(data),seconds=round(sum(times),3),exits=int(data.t.count()))
    (OUT/"reach_totals.json").write_text(json.dumps(info,indent=2)+"\n")
    print(info,flush=True)
    from reach_charts import charts
    charts(data, paths)
    return data,paths,counts,estimates


if __name__ == "__main__":
    report()
