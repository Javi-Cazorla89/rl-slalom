"""Exploratory paired spacing and braking tests for the frozen ski TD3 policies."""
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from evaluate import load_actor, td3_action
from ski import digest
from slalom import Slalom, course, pursuit
from training import completed, new_attempt, save_config

FOLDER = Path("work/paper/diagnostic")
STARTS = range(730000, 730200)
PACES = (12, 16)
EXTRA = 7.                 # metres added to each of the six short gaps


def layouts(seed):
    gates = course(seed, "rhythm")
    longer = [(x, y + EXTRA * (i - i // 3), w) for i, (x, y, w) in enumerate(gates)]
    return [("short", gates), ("long", longer)]


def race(env, actor, start, gates, pace):
    obs, _ = env.reset(seed=start, options=dict(gates=gates))
    brake, speed = 0., 0.
    while True:
        if actor is None:
            action = pursuit(env, env.view == "lookahead", pace)
        else:
            action = td3_action(actor, obs)
            if pace:
                action[1] = pursuit(env, False, pace)[1]
        brake += (1 + float(action[1])) / 2
        speed += env.state[3]
        obs, _, done, _, info = env.step(action)
        if done:
            break
    return [int(info["reason"] == "finish"), info["reason"], env.i, env.time, env.steps,
            speed / env.steps, brake / env.steps]


def test(view, seed):
    label = f"spacing_{view}_seed{seed}"
    if completed(label, FOLDER):
        return
    name = new_attempt(label, FOLDER)
    t0 = time.perf_counter()
    learned = view in ("P1", "P2")
    paces = (0, *PACES) if learned else PACES
    s = dict(name=name, folder=str(FOLDER), experiment="spacing and brake diagnostic", regime=view, steps=0,
             test_schedule="short and long matched layouts, all consecutive seeds, frozen policies",
             starts=list(STARTS), paces=paces, zero_pace="native", extra=EXTRA, threads=1,
             dynamics_sha256=digest("slalom.py"), evaluator_sha256=digest("evaluate.py"),
             diagnostic_sha256=digest(__file__), status="interrupted")
    env = Slalom(view)
    actor = None
    try:
        if learned:
            model = completed(f"td3_{view}_seed{seed}")
            train = json.loads(Path("configs", model + ".json").read_text())["settings"]
            assert train["dynamics_sha256"] == s["dynamics_sha256"]
            s["policy"] = train
            actor = load_actor(model)
        with (FOLDER / "results/raw" / f"{name}.csv").open("x", newline="") as f:
            w = csv.writer(f)
            w.writerow(["start", "layout", "pace", "finish", "reason", "passed", "seconds", "steps", "vy", "brake"])
            for start in STARTS:
                for layout, gates in layouts(start):
                    for pace in paces:
                        w.writerow([start, layout, pace, *race(env, actor, start, gates, pace)])
        s["status"] = "complete"
    finally:
        env.close()
        dt = time.perf_counter() - t0
        save_config("TD3" if learned else view, seed, s, dt, "diagnostic")
        print(name, round(dt, 2), s["status"], flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    for seed in range(30, 40):
        for view in ("P1", "P2"):
            test(view, seed)
    for view in ("pursuit", "lookahead"):
        test(view, 0)
