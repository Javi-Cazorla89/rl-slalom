"""Paired seed and course estimates for all fresh TD3 policies."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analysis import bootstrap_ci, write_table
from report import crossed
from sign_eval import DESIGN, SEEDS, STARTS, VIEWS, FIELDS, tests, verified, hashes, config
from ski import RAW, digest
from training import completed

PAIRS = (("P2", "Pbit"), ("Pbit", "P1"), ("P2", "P1"))


def read(view, seed):
    learned = view in VIEWS
    model = verified(view, seed, model=False) if learned else None
    name = completed(f"sign_eval_{view}_seed{seed}")
    if not name:
        raise ValueError(f"Missing evaluation for {view} seed {seed}")
    c = config(name)
    s = c["settings"]
    path = RAW / (name + ".csv")
    if (s["regime"] != view or c["seed"] != seed or s["model"] != model or s["checksums"] != hashes()
            or digest(path) != s["raw_sha256"] or s["test_schedule"] != DESIGN):
        raise ValueError("Evaluation mismatch " + name)
    if learned:
        tr = config(model)["settings"]
        if s["policy"] != tr or tr["test_schedule"] != DESIGN or tr["stream"] != seed * 8:
            raise ValueError("Training settings mismatch " + name)
        log = pd.read_csv(RAW / (model + ".csv"))
        if log.step.iloc[-1] != DESIGN["steps"] or not log.step.is_monotonic_increasing:
            raise ValueError("Training steps mismatch " + name)
    d = pd.read_csv(path)
    paces = DESIGN["brakes"] if learned else DESIGN["brakes"][1:]
    expected = [(i, p) for i in STARTS for p in paces]
    if list(zip(d.layout, d.pace)) != expected or tuple(d.columns) != FIELDS:
        raise ValueError("Unmatched layouts or brake conditions " + name)
    if (not np.isfinite(d.drop(columns="reason")).all().all() or not (d.finish == d.reason.eq("finish")).all()
            or not (d.finish == d.gates.eq(10)).all() or not d.seconds.between(0, 30).all()
            or not d.reason.isin(["finish","boundary","miss","deadline"]).all()):
        raise ValueError("Invalid episode outcomes " + name)
    return d.assign(view=view, seed=seed, completion=100*d.finish, loss=d.seconds.where(d.finish==1,60.),
                    loss30=d.seconds.where(d.finish==1,30.))


def interval(x):
    m = float(x.mean())
    lo, hi = crossed(x)
    a, b = bootstrap_ci(x.mean(axis=1))
    return dict(mean=m, low=float(lo), high=float(hi), seed_low=a, seed_high=b)


def show(r, fixed=False):
    a, b = ("seed_low", "seed_high") if fixed else ("low","high")
    return f"{r['mean']:.2f} [{r[a]:.2f}, {r[b]:.2f}]"


def summarise_runs(df):
    """Use paired training triples and the same course columns for every contrast."""
    def matrix(v, p, field="completion"):
        d = df[(df.view == v) & (df.pace == p)].pivot(index="seed", columns="layout", values=field)
        if list(d.columns) != list(STARTS) or list(d.index) != (list(SEEDS) if v in VIEWS else [0]):
            raise ValueError("Incomplete matrix")
        return d.to_numpy(dtype=float)

    values, scores, pairs = {}, [], []
    for p in DESIGN["brakes"]:
        title = str(p) if p else "Learned"
        for v in VIEWS + (DESIGN["rules"] if p else []):
            row = [title, v]
            for field in ("completion", "vy", "loss", "loss30"):
                x = matrix(v, p, field)
                # With a fixed rule there is no training sample to resample.
                if v in VIEWS:
                    r = interval(x)
                else:
                    lo, hi = bootstrap_ci(x[0])
                    r = dict(mean=float(x.mean()), low=lo, high=hi)
                values[f"{field}_{v}_{p}"] = r
                row.append(show(r))
            scores.append(row)
        for a,b in PAIRS:
            x = matrix(a,p) - matrix(b,p)
            r = interval(x)
            values[f"{a}_{b}_{p}"] = r
            pairs.append([title, f"{a} minus {b}", show(r), show(r,True), str(int((x.mean(1)>0).sum()))])
    change = (matrix("P2",16)-matrix("P1",16)) - (matrix("P2",12)-matrix("P1",12))
    values["interaction"] = interval(change)
    pairs.append(["16 vs 12", "P2 minus P1", show(values["interaction"]), show(values["interaction"],True),
                  str(int((change.mean(1)>0).sum()))])
    rows = []
    for j,i in enumerate(SEEDS):
        x,y,z = [matrix(v,16)[j].mean() for v in VIEWS]
        rows.append([str(i),*[f"{v:.2f}" for v in (x,y,z,z-y,y-x,z-x)]])
    return values, rows, scores, pairs


def report():
    df = pd.concat([read(v,i) for v,i in tests()])
    values, rows, scores, pairs = summarise_runs(df)
    settings = [config(verified(v,i,False))["settings"] for v in VIEWS for i in SEEDS]
    ignore = {"name","regime","stream","model_sha256","raw_sha256"}
    shared = [{k:v for k,v in s.items() if k not in ignore} for s in settings]
    if any(s != shared[0] for s in shared):
        raise ValueError("Unequal TD3 training settings")
    values["seconds"] = sum(config(s["name"])["seconds"] for s in settings)
    values["evaluation_seconds"] = sum(config(completed(f"sign_eval_{v}_seed{i}"))["seconds"] for v,i in tests())
    values.update(seeds=list(SEEDS), layouts=len(STARTS), episodes=len(df), checksums=hashes())
    write_table("sign_pairs", ["Target", "Contrast", "Crossed 95% CI", "Seeds only", "Positive seeds"],
                pairs, "Completion differences in percentage points. The last row is a difference of differences.")
    write_table("sign_scores", ["Target", "View", "Finish (%)", "Speed (m/s)", "Loss 60 (s)", "Loss 30 (s)"],
                scores, "Means and 95% intervals over seeds and layouts. Fixed rules resample only layouts.")
    write_table("sign_seeds", ["Seed", "P1", "Pbit", "P2", "P2 - Pbit", "Pbit - P1", "P2 - P1"],
                rows, "Completion in percent and differences in percentage points at a target of 16 m/s.")
    df.groupby(["seed","view","pace"])[["completion","vy","loss","loss30","gates","brake"]].mean().to_csv(
        "tables/sign_by_seed.csv")
    primary = values["P2_Pbit_16"]
    print(write_table("sign_primary",["Contrast","Crossed 95% CI","Seed 95% CI"],
                      [["P2 minus Pbit",show(primary),show(primary,True)]],
                      "Primary completion difference at 16 m/s in percentage points, paired by training seed and course."))
    path = Path("tables/sign_values.json")
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(values, indent=2, allow_nan=False)+"\n")
    tmp.replace(path)


if __name__ == "__main__":
    report()
