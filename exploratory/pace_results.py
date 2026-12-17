"""Fresh-course validation, preserving matched layouts and training seeds."""
import numpy as np

from analysis import write_table
from control_results import read, contrast
from report import crossed


def estimate(x):
    lo, hi = crossed(x)
    return f"{x.mean():.2f} [{lo:.2f}, {hi:.2f}]"


def report():
    df = read("explore_holdout_seed620000", 41200)
    for penalty in (30, 60):
        df[f"loss{penalty}"] = df.seconds.where(df.finish == 1, penalty)
    rows, pairs = [], []
    for bank, block in df.groupby("bank"):
        d = {}
        for (v, pace), a in block.groupby(["view", "pace"]):
            key = v + " " + pace
            d[key] = {}
            for col in ["finish", "seconds", "loss30", "loss60"]:
                x = a.pivot(index="seed", columns="start", values=col)
                assert list(x.columns) == list(range(620000, 620200))
                assert list(x.index) == ([-1] if v == "rule" else list(range(20)))
                assert np.isfinite(x).all().all()
                d[key][col] = x.to_numpy(dtype=float)
            rows.append([bank, key, str(a.finish.sum()), str(len(a)), f"{100*a.finish.mean():.3f}",
                         f"{a.time.mean():.3f}", f"{a.loss30.mean():.3f}", f"{a.loss60.mean():.3f}"])
        for ref in ["rule 12", "rule 14", "P2 own"]:
            a, b = d["P2 14"], d[ref]
            joint = (a["finish"] * b["finish"]).astype(bool)
            time = (a["seconds"] - b["seconds"])[joint]
            pairs.append([bank, ref, estimate(100*(a["finish"]-b["finish"])), str(len(time)),
                          f"{time.mean():.3f}" if len(time) else "undefined", estimate(a["loss30"]-b["loss30"]),
                          estimate(a["loss60"]-b["loss60"])])
        if bank == "rhythm":
            low = 100 * (d["P2 12"]["finish"] - d["P1 12"]["finish"])
            high = 100 * (d["P2 16"]["finish"] - d["P1 16"]["finish"])
            diff = [contrast("P2 minus P1, 12 m/s", low), contrast("P2 minus P1, 16 m/s", high),
                    contrast("Difference, 16 minus 12", high - low)]
    print(write_table("pace_holdout", ["Bank", "Controller", "Finished", "Starts", "Finish (%)", "Time", "30 s", "60 s"],
                      rows, "Fresh layouts, frozen models. Time on finishes only. Loss in seconds with 30 or 60 for failure."))
    print(write_table("pace_pairs", ["Bank", "Reference", "Finish (pp)", "Joint n", "Time", "30 s loss", "60 s loss"],
                      pairs, "P2 at 14 m/s minus reference. Joint finish time is pooled. Paired 95% intervals over seeds and layouts."))
    print(write_table("pace_interaction", ["Rhythm", "Seed interval", "Seed and course interval"], diff,
                      "Completion differences in percentage points on 200 fresh courses, 95% paired bootstrap intervals."))


if __name__ == "__main__":
    report()
