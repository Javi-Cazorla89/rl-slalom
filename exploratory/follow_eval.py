"""Development selection, held-out runs and same-direction probes for the follow-up."""
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from courses import conditions
from evaluate import load_actor
from follow_ski import ARMS, PREVIEW, SEEDS, FollowSlalom, feedback, shorten, hashes, config
from ski import RAW, digest, command
from slalom import Slalom, GRIP, BRAKE, DT, pursuit
from training import completed, new_attempt, save_config

DEV = range(710000, 710064)
TEST = range(700000, 700400)
PROBE = range(720000, 720200)
BANKS = ("standard", "mixed", "rhythm", "fast", "ice", "intermediate", "low")
TUNE = ("rhythm", "fast", "ice")
GRID = {"fixed": [12, 14, 16, 18], "geometry": [8, 12, 16, 20], "hybrid": [12, 14, 16, 18],
        "direct": [0., .1, .2, .3], "adaptive": [0, 1, 2, 3]}
FAMILIES = {"rules": ("fixed", "geometry"), "mix2": ("hybrid", "direct"), "pace2": ("adaptive",)}
COLUMNS = ["label", "setting", "training", "bank", "start", "finish", "reason", "seconds", "passed",
           "brake", "downhill", "saturated", "target", "impulse", "heading", "exit_speed", "second", "return"]


def options(bank, start):
    if bank == "mixed":
        return dict(gates=shorten(conditions("standard", start)["gates"]))
    if bank in ("low", "intermediate"):
        return dict(conditions("rhythm", start), grip=8. if bank == "low" else 11.25)
    return conditions(bank, start)


def approach(start, speed, gap):
    gates = conditions("rhythm", start)["gates"]
    shifted = [(x, 20. if i == 0 else 20. + gap + (y - gates[1][1]), w)
               for i, (x, y, w) in enumerate(gates)]
    return dict(gates=shifted, speed=speed)


def controls(env, obs, actor, label, value):
    """Steer, physical brake action and requested downhill speed where applicable."""
    vy = env.state[3]
    target = None
    if actor is None:
        target = value
        if label.startswith("geo"):
            target = 18.
            if env.i + 1 < len(env.gates):
                x, y, _ = env.gates[env.i]
                a, b, _ = env.gates[env.i + 1]
                target = max(10., 18. - value * abs(a - x) / (b - y))
        # Change only the steering calculation's grip assumption. Keep the actual physics intact.
        grip = env.grip
        if not label.endswith("True"):
            env.grip = GRIP
        try:
            u, b = pursuit(env, True, target)
        finally:
            env.grip = grip
        return float(u), float(b), target
    a = command(actor, obs)
    u, b = float(a[0]), float(a[1])
    if label in ("hybrid", "mix14", "base14"):
        target = value
    elif env.factors["target"]:
        target = max(10., 15 + 5 * b - (value if label == "adaptive" else 0))
    elif label == "direct":
        b = min(1., b + value)
    if target is not None:
        b = feedback(vy, target)
    return u, b, target


def race(env, actor, label, value, start, opt, probe=False):
    obs, _ = env.reset(seed=start, options=opt)
    brake = speed = sat = request = impulse = reward = 0.
    heading = exit_speed = None
    early = []
    while True:
        u, b, target = controls(env, obs, actor, label, value)
        if probe and env.i == 0:
            early.append((u, b))
        fraction = (1 + b) / 2
        if env.steps < 9:
            impulse += fraction * BRAKE * DT
        brake += fraction
        speed += env.state[3]
        sat += abs(u) >= .999
        request += target or 0.
        # The target, if present, has already been converted into the applied brake.
        obs, r, done, _, info = Slalom.step(env, (u, b))
        reward += r
        if env.steps == 9:
            heading = float(np.degrees(np.arctan2(env.state[2], env.state[3])))
        if exit_speed is None and info["miss"] is not None:
            exit_speed = float(np.hypot(*env.state[2:]))
        if done:
            break
    n = env.steps
    return [int(info["reason"] == "finish"), info["reason"], env.time, env.i, brake/n, speed/n, sat/n,
            request/n if target is not None else None, impulse, heading, exit_speed, int(env.i >= 2), reward], early


def settings_for(arm, selected):
    if selected is None:
        return [(label, x) for label in FAMILIES[arm] for x in GRID[label]]
    if arm == "rules":
        return [(label + suffix, value) for suffix in ("", "True") for label, value in
                [("rule12", 12), ("fixed", selected["fixed"]), ("geometry", selected["geometry"])]]
    rows = [(arm, 0)]
    if arm == "base2":
        rows.append(("base14", 14))
    if arm == "mix2":
        rows.append(("mix14", 14))
    rows.extend((label, selected[label]) for label in FAMILIES.get(arm, ()))
    return rows


def sources():
    return dict(hashes(), **{f: digest(f) for f in ("follow_eval.py", "courses.py", "evaluate.py")})


def record(stage, arm, seed, check=False):
    torch.set_num_threads(1)
    prefix = "tiny" if check else "follow"
    test = stage == "test"
    key = f"{prefix}_{stage}_{arm}_seed{seed}"
    who = "mix2" if arm == "rules" else arm
    if arm == "rules" and seed != 0:
        raise ValueError(key)
    model = None if arm == "rules" else completed(f"{prefix}_{arm}_seed{seed}")
    if arm != "rules" and (not model or config(model)["checksums"] != hashes()):
        raise ValueError(f"{key} needs a matching trained policy")
    lock = completed(prefix + "_selection_seed0") if test else None
    if test and (not lock or config(lock)["checksums"] != sources()):
        raise ValueError("No matching development choice")
    selected = config(lock)["selected"] if test else None
    candidates = settings_for(arm, selected)
    starts, banks = (TEST, BANKS) if test else (DEV, TUNE)
    probes = PROBE if test and arm in PREVIEW else []
    name = new_attempt(key)
    s = dict(name=name, folder=".", status="interrupted", experiment=stage, regime=arm, model=model,
             trained=config(model) if model else None, checksums=sources(), threads=1, steps=0,
             test_seeds=list(starts), test_schedule=list(banks), probes=list(probes), selection=lock,
             candidates=candidates, deterministic=True)
    t0 = time.perf_counter()
    try:
        actor = load_actor(model) if model else None
        env = FollowSlalom(who)
        with (RAW / (name + ".csv")).open("x", newline="") as f:
            w = csv.writer(f)
            w.writerow(COLUMNS)
            for bank in banks:
                for start in starts:
                    opt = options(bank, start)
                    for label, value in candidates:
                        row, _ = race(env, actor, label, value, start, opt)
                        w.writerow([label, value, seed, bank, start, *row])
            for start in probes:
                for entry in (14, 17):
                    previous = None
                    for gap in (12, 23):
                        opt = approach(start, entry, gap)
                        row, early = race(env, actor, arm, 0, start, opt, True)
                        if env.view != "P2" and previous is not None:
                            np.testing.assert_array_equal(early, previous)
                        previous = early
                        w.writerow([arm, 0, seed, f"pair{entry}_{gap}", start, *row])
        s["status"] = "complete"
    finally:
        save_config("PPO" if model else "hand", seed, s, time.perf_counter() - t0, stage)
    print(name, flush=True)


def members(stage):
    yield "rules", 0
    for seed in SEEDS:
        for arm in (ARMS if stage == "test" else ("mix2", "pace2")):
            yield arm, seed


def select(check=False):
    """One development choice per family. No test rows take part."""
    import pandas as pd
    t0 = time.perf_counter()
    prefix = "tiny" if check else "follow"
    rows, inputs = [], {}
    for arm, seed in members("dev"):
        name = completed(f"{prefix}_dev_{arm}_seed{seed}")
        if not name or config(name)["checksums"] != sources():
            raise ValueError(f"Missing development results for {arm} {seed}")
        path = RAW / (name + ".csv")
        inputs[name] = digest(path)
        a = pd.read_csv(path)
        expected = {(label, v, bank, start) for label, v in settings_for(arm, None) for bank in TUNE for start in DEV}
        actual = set(a[["label", "setting", "bank", "start"]].itertuples(index=False, name=None))
        if expected != actual or len(a) != len(expected) or not a.training.eq(seed).all():
            raise ValueError(name)
        rows.append(a)
    data = pd.concat(rows)
    data["loss"] = data.seconds.where(data.finish == 1, 60.)
    means = data.groupby(["label", "setting"]).loss.mean()
    chosen = {k: min(values, key=lambda x: means[k, x]) for k, values in GRID.items()}
    name = new_attempt(prefix + "_selection_seed0")
    with (RAW / (name + ".csv")).open("x", newline="") as f:
        w = csv.writer(f)
        w.writerow(["family", "setting", "loss", "selected"])
        for k, values in GRID.items():
            for x in values:
                w.writerow([k, x, means[k, x], int(chosen[k] == x)])
    s = dict(name=name, folder=".", experiment="development selection", regime="all", status="complete",
             inputs=inputs, selected=chosen, checksums=sources(), grid=GRID, test_schedule=list(TUNE),
             test_seeds=list(DEV), steps=0, threads=1)
    save_config("selection", 0, s, time.perf_counter() - t0, "selection")
    print(chosen, flush=True)
    return chosen


if __name__ == "__main__":
    if sys.argv[1:] == ["select"]:
        select()
    else:
        stage, arm, seed = sys.argv[1:]
        if stage not in ("dev", "test") or (arm, int(seed)) not in members(stage):
            sys.exit("Use follow_eval.py dev|test arm seed, or follow_eval.py select")
        record(stage, arm, int(seed))
