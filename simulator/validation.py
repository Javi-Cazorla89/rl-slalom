"""Check the reference trajectories under a smaller physics step and record the applied controls."""
import csv
import time
from pathlib import Path

import numpy as np

from courses import conditions, read_courses, MANIFEST
from slalom import Slalom, pursuit, SUBSTEPS
from training import completed, save_config, new_attempt
from analysis import write_table
from ski import digest, RAW


def test_pace(row, steps):
    seed = int(row["seed"])
    env = Slalom(substeps=steps)
    env.reset(seed=seed, options=conditions(row["bank"], seed))
    path = []
    while True:
        action = pursuit(env, True, float(row["pace"]))
        path.append([env.time, *env.state, *action])
        _, _, done, _, info = env.step(action)
        if done:
            path.append([env.time, *env.state, np.nan, np.nan])
            return info["reason"], env.time, path


def validate():
    name = new_attempt("validation_seed0")
    s = dict(name=name, folder=".", status="interrupted", experiment="validation", regime="preview",
             steps=[SUBSTEPS, 2 * SUBSTEPS], dynamics_sha256=digest("slalom.py"),
             manifest_sha256=digest(MANIFEST), script_sha256=digest("validation.py"),
             columns=["time", "x", "y", "vx", "vy", "turn", "brake"], test_schedule="all manifest rows")
    t0 = time.perf_counter()
    try:
        paths = {}
        with (RAW / (name + ".csv")).open("x", newline="") as f:
            w = csv.writer(f)
            w.writerow(["bank", "course", "seed", "pace", "seconds", "fine_reason", "fine_seconds"])
            for row in read_courses():
                result, t, path = test_pace(row, SUBSTEPS)
                if result != "finish" or abs(t - float(row["reference_time"])) > 1e-8:
                    raise ValueError(row)
                paths[row["bank"] + "_" + row["course"]] = np.asarray(path)
                reason, other, _ = test_pace(row, 2 * SUBSTEPS)
                w.writerow([row["bank"], row["course"], row["seed"], row["pace"], t, reason, other])
        with (RAW / (name + ".npz")).open("xb") as f:
            np.savez_compressed(f, **paths)
        s["status"] = "complete"
    finally:
        save_config("lookahead", 0, s, time.perf_counter() - t0, "validation")
    return name


def summary(name):
    import pandas as pd
    data = pd.read_csv(RAW / (name + ".csv"))
    rows = []
    for bank, block in data.groupby("bank", sort=False):
        a = block[block.fine_reason == "finish"]
        err = abs(a.seconds - a.fine_seconds) * 1000
        rows.append([bank, str(len(block)), str(len(a)), f"{err.median():.3f}", f"{err.max():.3f}"])
    print(write_table("validation", ["Bank", "Finishes at 10 ms", "At 5 ms", "Median (ms)", "Max (ms)"], rows,
                      "Absolute change in reference finish time on joint finishes when halving the integration step."))


if __name__ == "__main__":
    summary(completed("validation_seed0") or validate())
