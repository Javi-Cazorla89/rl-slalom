"""Score the saved direction-study actors and critics without learning."""
import csv
import json
from pathlib import Path
import sys
import time

from jobs import setup, group

if __name__ == "__main__":
    setup()

import numpy as np
import torch

from evaluate import td3_action, load_actor
from sign_eval import VIEWS, SEEDS, config, verified, hashes, members, tests, race
from ski import RAW, MODELS, digest
from slalom import Slalom, course, pursuit
from training import completed, new_attempt, save_config

PLAN = json.loads(Path("frozen_design.json").read_text())
LAYOUTS = range(PLAN["first"], PLAN["first"] + PLAN["count"])
AXES = PLAN["axes"]
STAGES = ("noise", "shape", "decoy", "value")
FIELDS = ["layout","condition","target","finish","reason","gates","seconds","steps","vy","brake"]
EXTRA = ["steer_limit","brake_limit","q1","q2","discounted"]


def checksums():
    return {**hashes(), **{f:digest(f) for f in ("frozen_design.json","frozen.py")}}


def jobs(stage):
    if stage == "shape":
        return tests()
    if stage == "value":
        return members()
    return [("Pbit" if stage == "noise" else "P2", i) for i in SEEDS]


def settings(stage):
    if stage == "noise":
        # The unaltered reference is the base row in the geometry sweep.
        return [str(p) for p in PLAN["reliability"] if p != 100]
    if stage == "value":
        return ["standard","rhythm"]
    if stage == "decoy":
        return [f"{a}_{s}" for a in AXES for s in ("base","high")]
    return ["base"] + [f"{a}_{s}" for a in AXES for s in ("low","high")]


def spread(gates, axis, scale):
    """Change one source of variation about its original midpoint, keeping the turn signs."""
    if scale == 1:
        return gates
    result = [gates[0]]
    for j in range(1, len(gates)):
        x, y, w = gates[j]
        dx, dy = x - gates[j-1][0], y - gates[j-1][1]
        if axis == "lateral":
            step = 4.15 + scale*(abs(dx) - 4.15)
            x = result[-1][0] + (step if dx > 0 else -step)
        elif axis == "gap":
            mid = 14.5 if j % 3 else 21.5
            y = result[-1][1] + mid + scale*(dy - mid)
        elif axis == "width":
            w = 2.05 + scale*(w - 2.05)
        result.append((x, y, w))
    return result


def error_draws(start):
    return np.random.default_rng(start + PLAN["noise_offset"]).random(9)


def replacement(gates, donor, axis):
    """The nine replacement inputs use the same normalisation as Slalom.observe."""
    a, b = np.asarray(gates), np.asarray(donor)
    if axis == "lateral":
        return 12, np.sign(np.diff(a[:,0])) * np.abs(np.diff(b[:,0])) / 6
    if axis == "gap":
        return 13, np.diff(b[:,1]) / 20
    return 14, b[1:,2] / 2.4


def altered(env, actor, start, gates, target, change):
    """Hold the altered cue fixed until the next gate, including after a missed turn becomes likely."""
    col, values = change
    obs, _ = env.reset(seed=start, options=dict(gates=gates))
    brake, speed = 0., 0.
    while True:
        if env.i < len(values):
            obs[col] = values[env.i]
        action = td3_action(actor, obs)
        action[1] = pursuit(env, False, target)[1]
        brake += (1 + float(action[1])) / 2
        speed += env.state[3]
        obs, _, done, _, info = env.step(action)
        if done:
            break
    return [int(info["reason"] == "finish"), info["reason"], env.i, env.time, env.steps,
            speed / env.steps, brake / env.steps]


def native(env, actor, model, start, gates):
    """Online critic predictions at entry and the discounted reward of the matching frozen rollout."""
    obs, _ = env.reset(seed=start, options=dict(gates=gates))
    action = td3_action(actor, obs)
    q1, q2 = model.critic(torch.from_numpy(obs[None]), torch.from_numpy(action[None]))
    brake, speed, total, discount = 0., 0., 0., 1.
    steer_limit, brake_limit = 0, 0
    while True:
        steer_limit += int(abs(action[0]) >= .99)
        brake_limit += int(abs(action[1]) >= .99)
        brake += (1 + float(action[1])) / 2
        speed += env.state[3]
        obs, r, done, _, info = env.step(action)
        total += discount * r
        discount *= model.gamma
        if done:
            break
        action = td3_action(actor, obs)
    return [int(info["reason"] == "finish"), info["reason"], env.i, env.time, env.steps,
            speed / env.steps, brake / env.steps, steer_limit, brake_limit, q1.item(), q2.item(), total]


def rows(stage, env, actor, model, start):
    base = course(start, PLAN["bank"])
    if stage == "value":
        for bank in settings(stage):
            j = start if bank == "rhythm" else start + PLAN["standard_offset"]
            yield [j, bank, 0, *native(env, actor, model, j, course(j, bank))]
        return
    if stage == "noise":
        true = np.sign(np.diff(np.asarray(base)[:,0]))
        draws = error_draws(start)
    if stage == "decoy":
        donor = course(start + PLAN["donor_offset"], PLAN["bank"])
    for condition in settings(stage):
        gates, change = base, None
        if stage == "noise":
            change = 11, np.where(draws < int(condition)/100, true, -true)
        elif condition != "base":
            axis, level = condition.split("_")
            scale = {"base":1, "low":PLAN["scales"][0], "high":PLAN["scales"][1]}[level]
            gates = spread(base, axis, scale)
            if stage == "decoy":
                change = replacement(gates, spread(donor, axis, scale), axis)
        for target in PLAN["targets"]:
            if change is None:
                result = race(env, actor, start, gates, target)
            else:
                result = altered(env, actor, start, gates, target, change)
            yield [start, condition, target, *result]


def stem(stage, view, seed):
    return f"fixed_{stage}_{view}_seed{seed}"


@torch.no_grad()
def score(stage, view, seed):
    torch.set_num_threads(1)
    actor, model, name = None, None, None
    if view in VIEWS:
        name = verified(view, seed)
        actor = load_actor(name)
        if stage == "value":
            from stable_baselines3 import TD3
            model = TD3.load(MODELS / (name + ".zip"), device="cpu")
            model.policy.set_training_mode(False)
    run = new_attempt(stem(stage, view, seed))
    s = dict(name=run, folder=".", experiment=stage, regime=view, steps=0, model=name, threads=1,
             policy=config(name)["settings"] if name else None, test_schedule=PLAN, checksums=checksums(),
             status="interrupted", deterministic=True, speed=14, grip=13, learning=False)
    env = Slalom(view)
    path = RAW / (run + ".csv")
    t0 = time.perf_counter()
    try:
        with path.open("x", newline="") as f:
            w = csv.writer(f)
            w.writerow(FIELDS + (EXTRA if stage == "value" else []))
            for j in LAYOUTS:
                w.writerows(rows(stage, env, actor, model, j))
        s.update(status="complete", raw_sha256=digest(path))
    finally:
        env.close()
        save_config("TD3" if name else view, seed, s, time.perf_counter() - t0, "fixed")
    print(run, round(time.perf_counter()-t0, 1), flush=True)


if __name__ == "__main__":
    if len(sys.argv) not in (2,3) or sys.argv[1] not in STAGES:
        sys.exit("Usage: python frozen.py noise|shape|decoy|value")
    stage = sys.argv[1]
    if len(sys.argv) == 2:
        group([["frozen.py", stage, i] for i in range(3)], n=3)
    else:
        pending = jobs(stage)
        for j in np.array_split(np.arange(len(pending)), 3)[int(sys.argv[2])]:
            view, seed = pending[j]
            if not completed(stem(stage, view, seed)):
                score(stage, view, seed)
