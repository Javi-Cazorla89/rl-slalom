"""Paired first-turn tests and an independently selected steering rule. Evaluation only."""
from itertools import product
import json
from pathlib import Path
import sys
import time

from jobs import setup, group

if __name__ == "__main__":
    setup()

import numpy as np
import torch

from reach import write, TRACE
from sign_eval import SEEDS, config, verified, hashes, load_actor, td3_action, race
from ski import RAW, digest
from slalom import Slalom, course, pursuit, GRIP
from training import completed, new_attempt, save_config

PLAN = json.loads(Path("recovery_design.json").read_text())
GRID = list(product(PLAN["shift"], PLAN["position"], PLAN["velocity"]))
ORIGINAL = GRID.index((.2, 3, 1))
FIRST = ["layout","pace","extra","reverse","passed","reason","t","x","y","u","v"]
RACE = ["layout","rule","finish","reason","gates","seconds","steps","vy","brake"]
VIEWS = ("P1","Pbit")


def layouts(stage):
    n = PLAN["validation_count"] if stage == "validation" else PLAN["count"]
    return range(PLAN[stage], PLAN[stage]+n)


def checksums():
    files = ("recovery.py","recovery_design.json","reach.py","jobs.py")
    return {**hashes(), **{f:digest(f) for f in files}}


def twins(gates):
    """Move the entire suffix downstream, preserving every subsequent gap."""
    return [gates[0]] + [(x, y+PLAN["extra_m"], w) for x,y,w in gates[1:]]


def first_pair(env, actor, start, gates, pace, reverse, path=None):
    """Record the first decision past gate one and whether both openings were cleared."""
    obs, _ = env.reset(seed=start, options=dict(gates=gates, flip=reverse))
    state = [None]*5
    if path is not None:
        path.append([env.time, *env.state, env.i])
    while True:
        action = td3_action(actor, obs)
        action[1] = pursuit(env, False, pace)[1]
        obs, _, done, _, info = env.step(action)
        if path is not None:
            path.append([env.time, *env.state, env.i])
        if env.i == 1 and state[0] is None:
            state = [env.time, *env.state]
        if done or env.i == 2:
            return [env.i, info["reason"] or "pair", *state]


def recovery(env, actor, seed, name, settings):
    rows, paths = [], []
    for start in layouts("recovery"):
        base = course(start, PLAN["bank"])
        for p in PLAN["targets"]:
            for extra, gates in [(0,base),(PLAN["extra_m"],twins(base))]:
                for reverse in (0,1):
                    key = [start,p,extra,reverse]
                    save = seed == SEEDS[0] and start == PLAN["recovery"] and p == PLAN["benchmark_target"]
                    path = [] if save else None
                    row = first_pair(env, actor, start, gates, p, reverse, path)
                    if save:
                        paths.extend([*key,*point] for point in path)
                    if reverse and env.view == "P1":
                        assert rows[-1][4:] == row
                    if extra:
                        assert rows[-2][6:] == row[2:]
                    rows.append(key + row)
    if paths:
        settings["path_sha256"] = write(name+"_path", FIRST[:4]+TRACE, paths)
    return write(name, FIRST, rows)


def steer(env, gains, pace):
    """Use the original preview rule with adjustable aim, position and exit-speed gains."""
    offset, kp, kv = gains
    x, y, vx, vy = env.state
    a, b, _ = env.gates[env.i]
    t = max(.35, (b-y)/max(vy,3.))
    exit_v = 0.
    if env.i+1 < len(env.gates):
        c, d, _ = env.gates[env.i+1]
        exit_v = (c-a)*vy/(d-b)
        a += offset*(c-a)
    accel = kp*(a-x-vx*t)/(t*t) - kv*(exit_v-vx)/t
    action = pursuit(env, False, pace)
    action[0] = min(1., max(-1., accel/env.grip))
    return action


def reference(env, start, gates, k):
    env.reset(seed=start, options=dict(gates=gates))
    brake, speed = 0., 0.
    while True:
        action = steer(env, GRID[k], PLAN["benchmark_target"])
        brake += (1 + float(action[1])) / 2
        speed += env.state[3]
        _, _, done, _, info = env.step(action)
        if done:
            return [int(info["reason"] == "finish"), info["reason"], env.i, env.time, env.steps,
                    speed/env.steps, brake/env.steps]


def select(rows):
    """Maximise finishes, then minimise time loss, then use grid order."""
    wins, loss = np.zeros(len(GRID)), np.zeros(len(GRID))
    for _, k, finish, _, _, seconds, *_ in rows:
        wins[k] += finish
        loss[k] += seconds if finish else 60
    return min(range(len(GRID)), key=lambda k:(-wins[k], loss[k], k))


def selected():
    name = completed("validation_grid_seed0")
    s = config(name)["settings"]
    assert s["checksums"] == checksums() and s["raw_sha256"] == digest(RAW/(name+".csv"))
    return s["selected"], s["raw_sha256"]


def benchmark(env, actor, stage, name, s):
    rows = []
    if stage == "validation":
        ids = range(len(GRID))
    else:
        s["selected"], s["validation_sha256"] = selected()
        ids = sorted({ORIGINAL, s["selected"]})
    for start in layouts(stage):
        gates = course(start, PLAN["bank"])
        if actor is None:
            for k in ids:
                rows.append([start,k,*reference(env,start,gates,k)])
        else:
            rows.append([start,-1,*race(env,actor,start,gates,PLAN["benchmark_target"])])
    if stage == "validation":
        s["selected"] = select(rows)
    s["gains"] = GRID[s["selected"]]
    return write(name, RACE, rows)


def stem(stage, view, seed):
    return f"{stage}_{view}_seed{seed}"


def score(stage, view, seed):
    if completed(stem(stage,view,seed)):
        return
    name = new_attempt(stem(stage,view,seed))
    model = verified(view,seed) if view in VIEWS else None
    s = dict(name=name, folder=".", experiment=stage, regime=view, steps=0, model=model, threads=1,
             test_schedule=PLAN, checksums=checksums(), status="interrupted", deterministic=True,
             speed=14, grip=GRIP, learning=False)
    env = Slalom(view)
    t0 = time.perf_counter()
    try:
        if model:
            s["policy"] = config(model)["settings"]
        actor = load_actor(model) if model else None
        if stage == "recovery":
            s["raw_sha256"] = recovery(env,actor,seed,name,s)
        else:
            s["raw_sha256"] = benchmark(env,actor,stage,name,s)
        s["status"] = "complete"
    finally:
        env.close()
        save_config("TD3" if model else "pursuit",seed,s,time.perf_counter()-t0,stage)
    print(name, s["status"], flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    if len(sys.argv) == 1:
        for i in SEEDS:
            for v in VIEWS:
                verified(v,i)
        group([["recovery.py", j] for j in range(3)], n=3)
    elif sys.argv[1:] == ["0"]:
        score("validation","grid",0)
        score("benchmark","rule",0)
        for i in SEEDS:
            score("benchmark","Pbit",i)
    elif sys.argv[1:] in (["1"],["2"]):
        for i in SEEDS:
            score("recovery",VIEWS[int(sys.argv[1])-1],i)
    else:
        sys.exit("Usage: python recovery.py")
