"""One resumable queue for the five follow-up experiments."""
import fcntl
from pathlib import Path
import sys
import time

from jobs import setup, run, group

if __name__ == "__main__":
    setup()

from follow_ski import SEEDS, ARMS, config, hashes, BUDGET, MODELS, digest
from follow_eval import members, sources
from training import completed


def training_jobs():
    for seed in SEEDS:
        for arm in ARMS:
            yield arm, seed


def pending(stage, jobs):
    prefix = "follow" if stage == "train" else "follow_" + stage
    return [(v, i) for v, i in jobs if not completed(f"{prefix}_{v}_seed{i}")]


def progress():
    print("Follow-up study")
    for stage, jobs in [("train", list(training_jobs())), ("dev", list(members("dev"))),
                        ("test", list(members("test")))]:
        remaining = pending(stage, jobs)
        print(f"{stage:8s} {len(jobs) - len(remaining):3d} / {len(jobs)}")
        if stage == "train":
            for arm in ARMS:
                print(f"  {arm:11s} {len(SEEDS) - sum(v == arm for v, _ in remaining):2d} / {len(SEEDS)}")
        if stage == "dev":
            lock = completed("follow_selection_seed0")
            print("Selected", config(lock)["selected"] if lock else "pending")
    print("Report", "ready" if Path("tables/follow_main.md").exists() else "pending")


def claim(file):
    try:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    return True


def verify_training():
    code = hashes()
    for arm, i in training_jobs():
        name = completed(f"follow_{arm}_seed{i}")
        if name:
            cfg = config(name)
            if cfg["checksums"] != code or cfg["steps_done"] != BUDGET or cfg["regime"] != arm:
                raise ValueError(f"{name}: different design")
            if digest(MODELS / (name + ".zip")) != cfg["model_sha256"]:
                raise ValueError(f"Missing or changed model {name}")


def study(lock):
    verify_training()
    jobs = [["follow_ski.py", v, i] for v, i in pending("train", training_jobs())]
    print(time.strftime("%F %T"), len(jobs), "training jobs pending", flush=True)
    # While the original queue has both slots, allow only one further process.
    while not claim(lock):
        if jobs:
            run(jobs.pop(0))
        else:
            time.sleep(20)
    print("Two training slots available", flush=True)
    group(jobs)
    verify_training()
    if pending("train", training_jobs()):
        raise RuntimeError("Training cohort incomplete")
    group([["follow_eval.py", "dev", v, i] for v, i in pending("dev", members("dev"))])
    if not completed("follow_selection_seed0"):
        run(["follow_eval.py", "select"])
    if config(completed("follow_selection_seed0"))["checksums"] != sources():
        raise ValueError("Selection belongs to a different design")
    group([["follow_eval.py", "test", v, i] for v, i in pending("test", members("test"))])
    run(["follow_report.py"])
    progress()
    print(time.strftime("%F %T"), "Follow-up complete", flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["status"]:
        progress()
    elif sys.argv[1:] in ([], ["run"]):
        with open("work/follow.lock", "a") as own, open("work/study.lock", "a") as original:
            if not claim(own):
                sys.exit("Follow-up queue already active")
            study(original)
    else:
        sys.exit("Usage: python follow_queue.py run | status")
