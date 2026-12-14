"""Rebuild the trial estimates and figure inputs from saved rows. Execute via reproduce.py."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("ski")
HOP = Path("hopper")
sys.path.insert(0, str(Path("..").resolve()))
from analysis import bootstrap_ci
from report import crossed, matrix
from ski import digest
from training import completed

OUT = Path("../work/rebuilt")
OUT.mkdir(parents=True, exist_ok=True)
SEEDS = range(30, 40)
VIEWS = ("P1", "P2")
BOTH = (*VIEWS, "pursuit", "lookahead")
D = {}
audit = []
seconds = {}


def number(x, places=2):
    v = f"{x:.{places}f}"
    return v.replace("-", "−") if float(v) else f"{0:.{places}f}"


def estimate(key, x, method="seed", places=2):
    x = np.asarray(x, dtype=float)
    a = x.mean(axis=1) if x.ndim == 2 else x
    lo, hi = crossed(x) if method == "both" else bootstrap_ci(a)
    m = x.mean()
    audit.append([key, method, m, lo, hi])
    D[key] = number(m, places)
    D[key+"I"] = f"[{number(lo, places)}, {number(hi, places)}]"
    D[key+"C"] = D[key] + " " + D[key+"I"]
    return m, lo, hi


def record(folder, name, stage):
    root = Path(folder)
    assert completed(name, root) == name
    config = json.loads((root / "configs" / (name + ".json")).read_text())
    seconds[stage] = seconds.get(stage, 0) + config["seconds"]
    s = config["settings"]
    for field, path in [("dynamics", Path("../slalom.py")), ("manifest", ROOT/"results/raw/courses.csv"),
                        ("protocol", Path("../PROTOCOL.md")), ("train", Path("../td3.py")), ("evaluator", Path("../evaluate.py")),
                        ("diagnostic", Path("diagnostic.py")),
                        ("holdout", Path("holdout.py"))]:
        if field + "_sha256" in s:
            assert digest(path) == s[field + "_sha256"], (field, name)
    if "plan_sha256" in s:
        assert hashlib.sha256(s["test_schedule"].encode()).hexdigest() == s["plan_sha256"]
    if "script_sha256" in s:
        assert digest("../validation.py") == s["script_sha256"]
    df = pd.read_csv(root / "results/raw" / (name + ".csv"))
    return df, s


def hopper():
    paths = {}
    for method in ("TD3", "DDPG"):
        a = []
        for i in range(5):
            df, s = record(HOP, f"hopper_{method}_seed{i}", "hopper")
            assert s["steps_done"] == 300000 and s["test_every"] == 5000 and s["threads"] == 1
            g = df.pivot(index="step", columns="reset_seed", values="return")
            assert list(g.columns) == list(range(3000, 3010)) and list(g.index) == list(range(5000,300001,5000))
            assert np.isfinite(g.values).all()
            a.append(g.values.mean(1))
        paths[method] = np.asarray(a)
    random, _ = record(HOP, "hopper_random_seed3000", "hopper")
    r = random["return"].mean()
    D["random"] = number(r)
    x, y = paths.values()
    for key, t in [("td", x), ("dd", y), ("diff", x-y), ("tdr", x-r), ("ddr", y-r)]:
        estimate(key, t[:, -1])
    estimate("last", (x-y)[:, -10:].mean(1))
    D["hwin"] = str(sum(x[:, -1] > y[:, -1]))
    D["hrange"] = number((x-y)[:, -1].min()) + " to " + number((x-y)[:, -1].max())
    D["unpair"] = " [%s, %s]" % tuple(number(z) for z in unpaired(x[:, -1], y[:, -1]))
    return paths


def unpaired(x, y):
    rng = np.random.default_rng(0)
    d = rng.choice(x, (10000, len(x))).mean(1) - rng.choice(y, (10000, len(y))).mean(1)
    return np.percentile(d, [2.5, 97.5])


def original():
    manifest = pd.read_csv(ROOT / "results/raw/courses.csv")
    assert len(manifest) == 1100 and manifest.rejections.sum() == 0
    v, _ = record(ROOT, "validation_seed0", "validation")
    assert len(v) == len(manifest) and v.fine_reason.eq("finish").all()
    D["finen"] = str(len(v))
    D["fine"] = number(abs(v.fine_seconds - v.seconds).max()*1000, 3)
    records, hashes = [], {}
    for view in (*BOTH, "random"):
        eps = []
        for seed in SEEDS if view in VIEWS else [0]:
            if view in VIEWS:
                log, policy = record(ROOT, f"td3_{view}_seed{seed}", "training")
                assert log.step.iloc[-1] == policy["steps_done"] == 1024000
                assert policy["threads"] == 1 and policy["regime"] == view
                eps.append(log.episodes.iloc[-1])
                hashes[view, seed] = policy["model_sha256"]
            stage = "cross" if view in VIEWS else "eval"
            d, s = record(ROOT, f"{stage}_{view}_seed{seed}", "native")
            if view in VIEWS:
                assert s["policy"]["model_sha256"] == hashes[view, seed]
            for col in ("bank", "course", "seed"):
                np.testing.assert_array_equal(d[col], manifest[col])
            assert (d.finish == d.reason.eq("finish")).all() and len(d) == 1100
            records.append(d.assign(view=view, training=seed))
        if eps:
            D[view+"eps"] = f"{min(eps):,}–{max(eps):,}"
    df = pd.concat(records)
    pairs = []
    for bank in ("standard", "rhythm", "fast", "ice"):
        a, b = [matrix(df, v, bank=bank) for v in VIEWS]
        for v in (*BOTH, "random"):
            x = matrix(df, v, bank=bank)
            if v in VIEWS:
                estimate(bank+v, 100*x)
            else:
                D[bank+v] = number(100*x.mean())
        delta = 100*(b-a)
        estimate(bank, delta)
        estimate(bank+"X", delta, "both")
        D[bank+"win"] = str(sum(delta.mean(1)>0))
        if bank == "rhythm":
            pairs = np.column_stack((a.mean(1), b.mean(1), delta.mean(1)))
            D["minwin"], D["maxwin"] = [number(f(pairs[:, 2]), 1) for f in (min,max)]
            joint = (a*b).astype(bool)
            estimate("drop", delta[:-1], "both")
            D["joint"] = str(joint.sum())
            D["onlyone"] = str(((a==1)&(b==0)).sum())
            D["onlytwo"] = str(((a==0)&(b==1)).sum())
            D["neither"] = str(((a==0)&(b==0)).sum())
            def diff(col):
                return matrix(df, "P2", col)-matrix(df, "P1", col)
            estimate("time", [z[k].mean() for z,k in zip(diff("seconds"),joint)])
            estimate("gates", diff("passed"))
            estimate("loss", diff("score"))
            estimate("half", diff("score")+30*(b-a))
            ref = matrix(df, "lookahead", "score")
            D["rloss"] = number(ref.mean())
            estimate("nativevs", matrix(df, "P2", "score")-ref)
            estimate("natfinish", 100*(b-matrix(df,"lookahead")))
            estimate("vcentre", 100*(b-matrix(df,"pursuit")))
    for v in VIEWS:
        h, mirror, far = [matrix(df, v, "heading", bank) for bank in ("side", "mirror", "spacing")]
        sign = np.where(matrix(df, v, "seed", "side") % 2, 1., -1.)
        estimate(v+"side", sign*(h-mirror))
        estimate(v+"dist", abs(h-far))
        if v == "P1":
            assert np.array_equal(h, mirror) and np.array_equal(h, far)
    return pairs, hashes


def fresh(folder, hashes):
    records = []
    hold = folder == "holdout"
    starts = range(740000,740400) if hold else range(730000,730200)
    for view in BOTH:
        for seed in SEEDS if view in VIEWS else [0]:
            stage = "holdout" if hold else "spacing"
            df, s = record(folder, f"{stage}_{view}_seed{seed}", folder)
            if view in VIEWS:
                assert s["policy"]["model_sha256"] == hashes[view, seed]
            expected = {(layout,pace) for layout in (["short"] if hold else ["short","long"]) for pace in s["paces"]}
            if hold and view == "P2":
                expected.add(("false",16))
            assert set(df.groupby(["layout","pace"]).groups) == expected
            for _, g in df.groupby(["layout","pace"]):
                assert list(g.start) == list(starts)
            assert (df.finish == df.reason.eq("finish")).all()
            records.append(df.assign(view=view, training=seed, loss=df.seconds.where(df.finish==1,60.)))
    d = pd.concat(records)
    D[folder+"n"] = f"{len(d):,}"
    d.groupby(["view","pace","layout","training"])[["finish","vy","loss","brake"]].mean().to_csv(OUT/(folder+".csv"))
    def get(v, pace, layout="short", col="finish"):
        x = d[(d.view==v)&(d.pace==pace)&(d.layout==layout)]
        return x.pivot(index="training", columns="start", values=col).to_numpy(dtype=float)
    return get


def follow(hashes):
    get = fresh("diagnostic", hashes)
    out = {}
    for pace in (0,12,16):
        for layout in ("short","long"):
            key = layout+str(pace)
            a, b = [100*get(v, pace, layout) for v in VIEWS]
            for v, m in zip(VIEWS, (a,b)):
                D[key+v] = number(m.mean())
            estimate(key,b-a,"both")
            out[key] = b-a
    estimate("length", out["short0"]-out["long0"], "both")
    estimate("screen", out["short16"]-out["short12"], "both")
    get = fresh("holdout", hashes)
    gaps, curves = {}, {}
    for p in (12,14,16):
        key = "h"+str(p)
        for v in BOTH:
            x = 100*get(v,p)
            curves[v,p] = estimate(key+v,x,"both")
            D[key+v+"speed"] = number(get(v,p,col="vy").mean())
            D[key+v+"loss"] = number(get(v,p,col="loss").mean())
        gaps[p] = 100*(get("P2",p)-get("P1",p))
        estimate(key, gaps[p], "both")
        for col in ("vy","loss","finish"):
            for v in ("P1","lookahead"):
                x = get("P2", p, col=col)-get(v,p,col=col)
                estimate(key+v+col+"d", x*(100 if col=="finish" else 1), "both")
    for penalty in (30,60):
        x = get("P2",16,col="loss") - (60-penalty)*(1-get("P2",16))
        estimate("safe"+str(penalty),x-get("lookahead",12,col="loss"),"both")
    estimate("risk",100*(get("P2",16)-get("lookahead",12)),"both")
    estimate("pacecost",get("P2",16,col="vy")-get("lookahead",12,col="vy"),"both")
    for v in BOTH:
        estimate("speedchange"+v,100*(get(v,16)-get(v,12)),"both")
    x = gaps[16]-gaps[12]
    estimate("interaction", x, "both")
    estimate("interactionS", x)
    D["iwins"] = str(sum(x.mean(1)>0))
    D["imin"] = number(min(x.mean(1)))
    D["imax"] = number(max(x.mean(1)))
    D["iminloo"] = number(min((x.sum(0)-i).mean()/9 for i in x))
    D["imaxloo"] = number(max((x.sum(0)-i).mean()/9 for i in x))
    real, false = get("P2",16), get("P2",16,"false")
    estimate("false",100*false,"both",3)
    estimate("mislead",100*(real-false),"both",3)
    estimate("still",100*(false-get("P1",16)),"both",3)
    D["rescued"] = str(((real==0)&(false==1)).sum())
    D["spoiled"] = str(((real==1)&(false==0)).sum())
    D["worse"] = str(sum((real-false).mean(1)<0))
    D["falsemin"] = number(100*min((real-false).mean(1)))
    D["falsemax"] = number(100*max((real-false).mean(1)))
    D["holdseed"] = [list(k.mean(1)) for k in [gaps[12], gaps[14], gaps[16], x, 100*(real-false)]]
    return curves


def summarise_paper():
    h = hopper()
    pairs, hashes = original()
    curves = follow(hashes)
    for k,t in seconds.items():
        D[k+"wall"] = number(t/3600 if k in ("hopper","training") else t, 2 if k in ("hopper","training") else 1)
    D["testwall"] = number(sum(t for k,t in seconds.items() if k not in ("hopper","training")),1)
    (OUT/"values.json").write_text(json.dumps(D,ensure_ascii=False,indent=2))
    pd.DataFrame(audit,columns=["key","bootstrap","mean","lo","hi"]).to_csv(OUT/"estimates.csv",index=False)
    np.savez(OUT/"charts.npz",pairs=pairs,curves=np.array([[curves[v,p] for p in (12,14,16)] for v in BOTH]),**h)


if __name__ == "__main__":
    summarise_paper()
