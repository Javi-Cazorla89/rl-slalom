"""Exploratory paired spacing, direction and pacing interventions. No retraining."""
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from evaluate import load_actor
from ski import command, RAW, digest
from slalom import Slalom, pursuit, course, VIEWS
from training import completed, new_attempt, save_config

STARTS = range(610000, 610100)
PACES = ("own", 12, 14, 16, 18)


def layouts(seed):
    """Reuse the standard course draws, changing turn probability or shortening six gaps by 7 m."""
    reference = course(seed)
    for p in (.78, .50):
        rng = np.random.default_rng(seed)
        side = rng.choice([-1, 1])
        x, y = 0., 0.
        short, long = [], []
        for i in range(len(reference)):
            if i and rng.random() < p:
                side *= -1
            if abs(x + side * 6) > 12:
                side *= -1
            y += rng.uniform(19, 24)
            x += side * rng.uniform(2.5, 5.8) * (0.65 if i == 0 else 1)
            w = rng.uniform(1.8, 2.3)
            long.append((x, y, w))
            short.append((x, y - 7 * (i - i // 3), w))
        if p == .78:
            assert long == reference
        yield p, "long", long
        yield p, "mixed", short


def score(view, actor, start, gates, pace):
    env = Slalom(view)
    obs, _ = env.reset(seed=start, options=dict(gates=gates))
    brake, speed, full = 0., 0., 0.
    while True:
        action = command(actor, obs)
        if pace != "own":
            # The brake law depends on downhill speed alone, even for the one-gate policy.
            action[1] = pursuit(env, False, pace)[1]
        brake += (1 + float(action[1])) / 2
        full += abs(float(action[0])) >= .999
        speed += env.state[3]
        obs, _, done, _, info = env.step(action)
        if done:
            break
    return [int(info["reason"] == "finish"), info["reason"], env.time, env.i, brake/env.steps,
            speed/env.steps, full/env.steps]


def run():
    torch.set_num_threads(1)
    name = new_attempt("explore_spacing_seed610000")
    t0 = time.perf_counter()
    s = dict(name=name, folder=".", status="interrupted", experiment="exploratory geometry and pacing",
             regime=list(VIEWS), threads=1, test_seeds=list(STARTS), test_schedule="deterministic, unfiltered",
             paces=list(PACES), steps=0, models={}, checksums={f: digest(f) for f in
             ["spacing_check.py", "slalom.py", "ski.py", "evaluate.py"]})
    designs = {start: list(layouts(start)) for start in STARTS}
    try:
        with (RAW / (name + ".csv")).open("x", newline="") as f:
            w = csv.writer(f)
            w.writerow(["view", "seed", "start", "reversal", "spacing", "pace", "finish", "reason",
                        "seconds", "passed", "brake", "mean_vy", "full_turn"])
            for i in range(20):
                for v in VIEWS:
                    model = completed(f"ski_{v}_seed{i}")
                    cfg = json.loads(Path("configs", model + ".json").read_text())
                    assert cfg["settings"]["dynamics_sha256"] == digest("slalom.py")
                    s["models"][model] = cfg["settings"]
                    actor = load_actor(model)
                    for start, options in designs.items():
                        for p, spacing, gates in options:
                            paces = PACES if p == .50 and spacing == "mixed" else ["own"]
                            for pace in paces:
                                w.writerow([v, i, start, p, spacing, pace, *score(v, actor, start, gates, pace)])
                f.flush()
                print(i, round(time.perf_counter() - t0, 1), flush=True)
        s["status"] = "complete"
    finally:
        save_config("PPO", 610000, s, time.perf_counter() - t0, "exploratory")


if __name__ == "__main__":
    run()
