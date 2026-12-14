"""Frozen TD3 evaluation on the fresh unfiltered course bank."""
import csv
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from evaluate import load_actor, td3_action
from ski import RAW, MODELS, digest
from slalom import Slalom, course, pursuit
from training import completed, new_attempt, save_config

DESIGN = json.loads(Path("sign_design.json").read_text())
VIEWS, SEEDS = DESIGN["views"], DESIGN["seeds"]
STARTS = range(DESIGN["first_layout"], DESIGN["first_layout"] + DESIGN["layouts"])
FILES = ("sign_design.json", "sign_td3.py", "sign_eval.py", "slalom.py", "ski.py", "training.py", "evaluate.py")
FIELDS = ("layout", "pace", "finish", "reason", "gates", "seconds", "steps", "vy", "brake")


def hashes():
    return {f: digest(f) for f in FILES}


def members():
    return [(v, i) for i in SEEDS for v in VIEWS]


def tests():
    return members() + [(v, 0) for v in DESIGN["rules"]]


def config(name):
    return json.loads(Path("configs", name + ".json").read_text())


def verified(view, seed, model=True):
    name = completed(f"sign_{view}_seed{seed}")
    if not name:
        raise ValueError(f"Missing training run for {view} seed {seed}")
    c = config(name)
    s = c["settings"]
    if (s["checksums"] != hashes() or s["steps_done"] != DESIGN["steps"] or s["regime"] != view
            or c["method"] != "TD3" or c["seed"] != seed or s["raw_sha256"] != digest(RAW / (name + ".csv"))):
        raise ValueError("Training record mismatch " + name)
    if model and digest(MODELS / (name + ".zip")) != s["model_sha256"]:
        raise ValueError("Model mismatch " + name)
    return name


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


def score(view, seed):
    torch.set_num_threads(1)
    learned = view in VIEWS
    model = verified(view, seed) if learned else None
    paces = DESIGN["brakes"] if learned else DESIGN["brakes"][1:]
    name = new_attempt(f"sign_eval_{view}_seed{seed}")
    s = dict(name=name, folder=".", experiment="sign_eval", regime=view, steps=0, model=model, threads=1,
             test_schedule=DESIGN, paces=paces, checksums=hashes(), status="interrupted")
    env = Slalom(view)
    t0 = time.perf_counter()
    try:
        if model:
            s["policy"] = config(model)["settings"]
        actor = load_actor(model) if model else None
        path = RAW / (name + ".csv")
        with path.open("x", newline="") as f:
            w = csv.writer(f)
            w.writerow(FIELDS)
            for start in STARTS:
                gates = course(start, DESIGN["bank"])
                for pace in paces:
                    w.writerow([start, pace, *race(env, actor, start, gates, pace)])
        s.update(status="complete", raw_sha256=digest(path))
    finally:
        env.close()
        save_config("TD3" if learned else view, seed, s, time.perf_counter() - t0, "sign_eval")
    print(name, s["status"], flush=True)


if __name__ == "__main__":
    v, i = sys.argv[1], int(sys.argv[2])
    if (v, i) not in tests():
        sys.exit("Unknown view or seed")
    for run in members():
        verified(*run, model=False)
    score(v, i)
