"""Frozen-policy tests, counterfactual continuations and fixed reference policies."""
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from courses import conditions, read_courses, MANIFEST, PROBES
from ski import RAW, MODELS, digest, weights, command
from slalom import Slalom, VIEWS, pursuit, LIMIT, DT
from training import new_attempt, save_config, completed

REFERENCES = ("random", "pursuit", "lookahead")
SEEDS = range(20)
COLUMNS = ["bank", "course", "seed", "flip", "passed", "finish", "seconds", "score", "reason",
           "heading", "steer", "brake", "crossing", "return"]


def load_actor(name):
    """Load a completed local model only if its checksum matches the training record."""
    from stable_baselines3 import PPO
    cfg = json.loads(Path("configs", name + ".json").read_text())
    path = MODELS / (name + ".zip")
    if cfg["settings"]["model_sha256"] != digest(path):
        raise ValueError(f"{name}: model mismatch")
    if cfg["method"] == "TD3":
        from stable_baselines3 import TD3
        actor = TD3.load(path, device="cpu").actor.mu
        return [(layer.weight.detach().numpy(), layer.bias.detach().numpy()) for layer in actor[::2]]
    return weights(PPO.load(path, device="cpu"))


def td3_action(layers, obs):
    for w, b in layers[:-1]:
        obs = np.maximum(0., w @ obs + b)
    w, b = layers[-1]
    return np.tanh(w @ obs + b)


def race(view, layers, bank, seed, flip=False, trace=False, td3=False):
    """Score one fixed course including failures. Heading is measured 0.7 seconds from entry."""
    env = Slalom(view)
    opt = conditions(bank, seed)
    obs, _ = env.reset(seed=seed, options=dict(opt, flip=flip))
    if view == "random":
        env.action_space.seed(seed + 500000)
    history, early = [], []
    total, offset = 0., None
    heading = None
    while True:
        if view == "random":
            action = env.action_space.sample()
        elif view in REFERENCES:
            action = pursuit(env, view == "lookahead")
        else:
            action = td3_action(layers, obs) if td3 else command(layers, obs)
        if trace:
            history.append((env.time, *env.state, *action, env.i))
        if env.steps < 7:
            early.append(action)
        obs, r, done, _, info = env.step(action)
        total += r
        if env.steps == 7:
            heading = float(np.degrees(np.arctan2(env.state[2], env.state[3])))
        if offset is None:
            offset = info["miss"]
        if done:
            break
    if trace:
        history.append((env.time, *env.state, *action, env.i))
    finish = int(info["reason"] == "finish")
    score = env.time if finish else 2 * LIMIT * DT
    steer, brake = np.mean(early, axis=0)
    return [int(flip), env.i, finish, env.time, score, info["reason"], heading, float(steer),
            float((1 + brake) / 2), offset, total], history


def score(view, seed, td3=False):
    torch.set_num_threads(1)
    rows = read_courses()
    stage = "td3" if td3 else "ski"
    prefix = "cross" if td3 else "eval"
    model = None if view in REFERENCES else completed(f"{stage}_{view}_seed{seed}")
    if not model and view not in REFERENCES:
        raise ValueError("Missing trained policy")
    name = new_attempt(f"{prefix}_{view}_seed{seed}")
    s = dict(name=name, folder=".", experiment="evaluation", regime=view, model=model, threads=1,
             deterministic=view != "random", test_banks=dict.fromkeys(sorted({r["bank"] for r in rows})),
             action_seed_offset=500000 if view == "random" else None, manifest_sha256=digest(MANIFEST),
             dynamics_sha256=digest("slalom.py"), protocol_sha256=digest("PROTOCOL.md"),
             evaluator_sha256=digest("evaluate.py"), status="interrupted")
    for bank in s["test_banks"]:
        s["test_banks"][bank] = [int(r["seed"]) for r in rows if r["bank"] == bank]
    t0 = time.perf_counter()
    try:
        if model:
            train = json.loads(Path("configs", model + ".json").read_text())["settings"]
            for key in ("dynamics_sha256", "protocol_sha256"):
                if s[key] != train[key]:
                    raise ValueError(f"{key} changed since training")
            s["policy"] = train
        actor = load_actor(model) if model else None
        with (RAW / f"{name}.csv").open("x", newline="") as f, (RAW / f"{name}_traces.csv").open("x", newline="") as g:
            w, traces = csv.writer(f), csv.writer(g)
            w.writerow(COLUMNS)
            traces.writerow(["bank", "course", "seed", "flip", "t", "x", "y", "vx", "vy", "turn", "brake", "passed"])
            commands = {}
            for row in rows:
                bank, i, start = row["bank"], int(row["course"]), int(row["seed"])
                modes = [False, True] if view == "Pbit" and bank in PROBES else [False]
                for flip in modes:
                    keep = i < 2 or (bank in PROBES and seed == 0)
                    check = bank in PROBES and view in ("P1", "Pbit")
                    result, path = race(view, actor, bank, start, flip, keep or check, td3)
                    if check:
                        # Identical visible cues must give identical commands up to the first crossing.
                        key = (start, view == "Pbit" and ((bank == "mirror") != flip))
                        u = np.asarray([a[5:7] for a in path[:-1] if a[7] == 0])
                        np.testing.assert_array_equal(u, commands.setdefault(key, u))
                    if not keep:
                        path = []
                    w.writerow([bank, i, start, *result])
                    for point in path:
                        traces.writerow([bank, i, start, int(flip), *point])
        s["status"] = "complete"
    finally:
        save_config("TD3" if td3 else "PPO" if model else view, seed, s, time.perf_counter() - t0, "evaluation")
    print(name, flush=True)


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4) or sys.argv[1] not in VIEWS + REFERENCES:
        sys.exit("Usage: python evaluate.py view seed")
    score(sys.argv[1], int(sys.argv[2]), sys.argv[3:] == ["td3"])
