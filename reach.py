"""Recover the first exit state and example paths by exact replay of the direction study."""
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import time

from jobs import setup, group

if __name__ == "__main__":
    setup()

import numpy as np
import torch

from sign_eval import DESIGN, STARTS, FIELDS, members, config, verified, hashes, load_actor, td3_action
from ski import RAW, digest
from slalom import Slalom, course, pursuit, RADIUS, GRIP, BRAKE
from training import completed, new_attempt, save_config

PLAN = json.loads(Path("reach_design.json").read_text())
EXIT = ["layout","pace","t","x","y","u","v","brake"]
TRACE = ["t","x","y","u","v","passed"]


def checksums():
    return {**hashes(), **{f:digest(f) for f in ("reach.py","reach_design.json")}}


def margin(x, y, u, v, brake, gate, drift=True):
    """Metres of spare lateral reach at the next opening under a constant acceleration limit."""
    gx, gy, w = gate
    t = (gy-y)/v
    a = np.minimum((u*u+v*v)/RADIUS, np.sqrt(GRIP**2 - (BRAKE*brake)**2))
    return w + .5*a*t*t - np.abs(gx-x-(u*t if drift else 0))


def replay(env, actor, start, gates, pace, path=None):
    """Reconstruct the original row while recording the first available decision past gate one."""
    obs, _ = env.reset(seed=start, options=dict(gates=gates))
    brake, speed, state = 0., 0., None
    if path is not None:
        path.append([env.time, *env.state, env.i])
    while True:
        action = td3_action(actor, obs)
        if pace:
            action[1] = pursuit(env, False, pace)[1]
        fraction = (1 + float(action[1])) / 2
        if env.i == 1 and state is None:
            state = [start, pace, env.time, *env.state, fraction]
        brake += fraction
        speed += env.state[3]
        obs, _, done, _, info = env.step(action)
        if path is not None:
            path.append([env.time, *env.state, env.i])
        if done:
            break
    row = [start, pace, int(info["reason"] == "finish"), info["reason"], env.i, env.time,
           env.steps, speed/env.steps, brake/env.steps]
    return row, state


def stem(view, seed):
    return f"reach_{view}_seed{seed}"


def write(name, columns, rows):
    path = RAW / (name + ".csv")
    with path.open("x", newline="") as f:
        w = csv.writer(f)
        w.writerow(columns)
        w.writerows(rows)
    return digest(path)


def score(view, seed):
    torch.set_num_threads(1)
    model = verified(view, seed)
    source = completed(f"sign_eval_{view}_seed{seed}")
    original = config(source)["settings"]
    if original["model"] != model or original["raw_sha256"] != digest(RAW / (source + ".csv")):
        raise ValueError("Source mismatch " + source)
    name = new_attempt(stem(view,seed))
    s = dict(name=name, folder=".", experiment="reach", regime=view, steps=0, model=model, threads=1,
             policy=config(model)["settings"], source_run=source, test_schedule=PLAN, checksums=checksums(),
             status="interrupted", deterministic=True, speed=14, grip=GRIP, learning=False)
    actor = load_actor(model)
    env = Slalom(view)
    t0 = time.perf_counter()
    try:
        log, exits, path = io.StringIO(newline=""), [], []
        w = csv.writer(log)
        w.writerow(FIELDS)
        for start in STARTS:
            gates = course(start, DESIGN["bank"])
            for p in DESIGN["brakes"]:
                keep = view == "P2" and start == STARTS[0] and p == 0
                row, state = replay(env, actor, start, gates, p, path if keep else None)
                w.writerow(row)
                if state:
                    exits.append(state)
        s["replayed_sha256"] = hashlib.sha256(log.getvalue().encode()).hexdigest()
        if s["replayed_sha256"] != original["raw_sha256"]:
            raise ValueError("Could not reproduce " + source)
        s["raw_sha256"] = write(name, EXIT, exits)
        if path:
            s["path_sha256"] = write(name + "_path", TRACE, path)
        s["status"] = "complete"
    finally:
        env.close()
        save_config("TD3", seed, s, time.perf_counter()-t0, "reach")
    print(name, len(exits), flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        group([["reach.py", j] for j in range(3)], n=3)
    else:
        for view, seed in members()[int(sys.argv[1])::3]:
            if not completed(stem(view,seed)):
                score(view,seed)
