"""Exploratory swaps of the steering and brake commands on new, unfiltered layouts."""
import csv
import json
import time
from pathlib import Path

import torch

from evaluate import load_actor
from ski import command, RAW, digest
from slalom import Slalom, pursuit, course
from training import completed, new_attempt, save_config

STARTS = range(600000, 600100)
PACES = (12, 14, 16, 18)
FIELDS = ["bank", "start", "seed", "steering", "braking", "finish", "reason", "seconds", "passed",
          "mean_vy", "mean_brake", "peak_brake", "full_turn", "discounted", "reward", "loss"]


def trial(gates, seed, layers, steering, braking):
    env = Slalom("P2")
    obs, _ = env.reset(seed=seed, options=dict(gates=gates))
    net, rule = "PPO" in (steering, braking), steering == "rule" or braking in PACES
    discounted = reward = speed = brakes = peak = full = 0.
    while True:
        speed += env.state[3]
        if net:
            action = command(layers, obs)
        if rule:
            fixed = pursuit(env, True, braking if braking in PACES else 12)
        u = float(action[0] if steering == "PPO" else fixed[0])
        b = float(action[1] if braking == "PPO" else -1. if braking == "off" else fixed[1])
        brakes += (b + 1.) / 2
        peak = max(peak, (b + 1.) / 2)
        full += abs(u) >= .999
        obs, r, done, _, info = env.step((u, b))
        discounted += .99 ** (env.steps - 1) * r
        reward += r
        if done:
            break
    n = env.steps
    finish = int(info["reason"] == "finish")
    return [steering, braking, finish, info["reason"], env.time, env.i, speed/n, brakes/n, peak,
            full/n, discounted, reward, env.time if finish else 60.]


def run():
    torch.set_num_threads(1)
    name = new_attempt("explore_brakes_seed600000")
    t0 = time.perf_counter()
    settings = dict(name=name, folder=".", status="interrupted", experiment="exploratory control swaps",
                    regime="P2", threads=1, test_seeds=list(STARTS), test_schedule="deterministic, unfiltered",
                    paces=list(PACES), steps=0, models={}, gamma=.99,
                    checksums={f: digest(f) for f in ["brake_check.py", "slalom.py", "ski.py", "evaluate.py"]})
    try:
        with (RAW / (name + ".csv")).open("x", newline="") as f:
            w = csv.writer(f)
            w.writerow(FIELDS)
            for i in [-1, *range(20)]:
                layers = None
                if i >= 0:
                    model = completed(f"ski_P2_seed{i}")
                    cfg = json.loads(Path("configs", model + ".json").read_text())
                    assert cfg["settings"]["dynamics_sha256"] == digest("slalom.py")
                    settings["models"][model] = cfg["settings"]
                    layers = load_actor(model)
                for bank in ["standard", "rhythm"]:
                    if i < 0:
                        pairs = [("rule", b) for b in (*PACES, "off")]
                    else:
                        pairs = [("PPO", "PPO"), ("rule", "PPO"), ("PPO", 12)]
                        if bank == "rhythm":
                            pairs += [("PPO", b) for b in (14, 16, 18, "off")]
                    for start in STARTS:
                        gates = course(start, bank)
                        for steering, braking in pairs:
                            w.writerow([bank, start, i, *trial(gates, start, layers, steering, braking)])
                f.flush()
                print(i, round(time.perf_counter() - t0, 1), flush=True)
        settings["status"] = "complete"
    finally:
        save_config("PPO and lookahead", 600000, settings, time.perf_counter() - t0, "exploratory")


if __name__ == "__main__":
    run()
