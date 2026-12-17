"""Fresh-course check of the exploratory pacing findings, using the same frozen networks."""
import csv
import json
import time
from pathlib import Path

import torch

from courses import conditions
from evaluate import load_actor
from ski import command, RAW, digest
from slalom import Slalom, pursuit
from training import completed, new_attempt, save_config

STARTS = range(620000, 620200)
BANKS = ("rhythm", "ice", "fast")
CHECK = ("After the two exploratory sweeps, compare P2 with a 14 m/s target against original P2 and "
         "lookahead at 12 and 14 on new unfiltered layouts. Primary practical comparison is 60 s loss "
         "against lookahead at 12 on rhythm. Report 30 s loss, completion, time on joint finishes, "
         "fast and ice as sensitivity checks. Test whether (P2 minus P1 completion at 16) minus "
         "(P2 minus P1 at 12) is positive on rhythm. Paired 95% crossed bootstrap. Same training seeds.")


def trial(view, actor, start, options, pace):
    env = Slalom(view)
    obs, _ = env.reset(seed=start, options=options)
    while True:
        if actor is None:
            action = pursuit(env, True, pace)
        else:
            action = command(actor, obs)
            if pace != "own":
                action[1] = pursuit(env, False, pace)[1]
        obs, _, done, _, info = env.step(action)
        if done:
            break
    return [int(info["reason"] == "finish"), info["reason"], env.time, env.i]


def run():
    torch.set_num_threads(1)
    name = new_attempt("explore_holdout_seed620000")
    t0 = time.perf_counter()
    s = dict(name=name, folder=".", status="interrupted", experiment=CHECK, regime=["P1", "P2", "rule"],
             threads=1, test_seeds=list(STARTS), test_schedule=list(BANKS), steps=0, models={},
             checksums={f: digest(f) for f in ["pace_holdout.py", "slalom.py", "ski.py", "courses.py", "evaluate.py"]})
    options = {bank: {i: conditions(bank, i) for i in STARTS} for bank in BANKS}
    try:
        with (RAW / (name + ".csv")).open("x", newline="") as f:
            w = csv.writer(f)
            w.writerow(["view", "seed", "start", "bank", "pace", "finish", "reason", "seconds", "passed"])
            for i in [-1, *range(20)]:
                for v in (["rule"] if i == -1 else ["P1", "P2"]):
                    actor = None
                    if i >= 0:
                        model = completed(f"ski_{v}_seed{i}")
                        cfg = json.loads(Path("configs", model + ".json").read_text())
                        assert cfg["settings"]["dynamics_sha256"] == digest("slalom.py")
                        s["models"][model] = cfg["settings"]
                        actor = load_actor(model)
                    for bank in BANKS:
                        paces = {"rule": [12, 14], "P1": [], "P2": ["own", 14]}[v]
                        if v != "rule" and bank == "rhythm":
                            paces += [12, 16]
                        for pace in paces:
                            for start in STARTS:
                                result = trial(v, actor, start, options[bank][start], pace)
                                w.writerow([v, i, start, bank, pace, *result])
                f.flush()
                print(i, round(time.perf_counter() - t0, 1), flush=True)
        s["status"] = "complete"
    finally:
        save_config("PPO and lookahead", 620000, s, time.perf_counter() - t0, "exploratory")


if __name__ == "__main__":
    run()
