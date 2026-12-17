"""Resume the study. Only an entire cohort of frozen policies opens its test bank."""
import fcntl
import json
from pathlib import Path
import sys
import time

from jobs import setup, run, group


def pending(stage, views, seeds):
    from training import completed
    return [(v, s) for s in seeds for v in views if not completed(f"{stage}_{v}_seed{s}")]


def progress():
    from slalom import VIEWS
    stages = [("hopper", ["PPO", "A2C"], range(5)), ("pilot", VIEWS, range(70, 73)),
              ("ski", VIEWS, range(20)), ("eval", VIEWS, range(20)),
              ("td3", ["P1", "P2"], range(30, 40)), ("cross", ["P1", "P2"], range(30, 40))]
    for stage, views, seeds in stages:
        count = len(views) * len(seeds)
        print(f"{stage:8s} {count - len(pending(stage, views, seeds)):3d} / {count}")


def prerequisites(wait):
    from slalom import VIEWS
    if wait:
        while pending("hopper", ("PPO", "A2C"), range(5)) or pending("pilot", VIEWS, range(70, 73)):
            for name in ("hopper", "pilots"):
                path = Path(f"work/{name}.err")
                if path.exists() and "Traceback (most recent call last)" in path.read_text():
                    raise RuntimeError(f"Check {path} before resuming")
            time.sleep(20)
    else:
        run(["jobs.py"])
        run(["pilots.py"])
    run(["courses.py"])
    run(["hopper_results.py"])
    run(["-m", "pytest", "-q"])


def experiments():
    from slalom import VIEWS
    from training import completed
    from ski import digest
    from evaluate import REFERENCES
    for v in VIEWS:
        for seed in range(70, 73):
            path = Path("configs", completed(f"pilot_{v}_seed{seed}") + ".json")
            s = json.loads(path.read_text())["settings"]
            if s["dynamics_sha256"] != digest("slalom.py"):
                raise ValueError(f"{path}: different dynamics")
    group([["ski.py", "ski", v, i] for v, i in pending("ski", VIEWS, range(20))])
    run(["dashboard.py"])
    refs = pending("eval", REFERENCES, [0])
    group([["evaluate.py", v, i] for v, i in refs + pending("eval", VIEWS, range(20))])
    run(["report.py"])
    group([["td3.py", v, i] for v, i in pending("td3", ("P1", "P2"), range(30, 40))])
    group([["evaluate.py", v, i, "td3"] for v, i in pending("cross", ("P1", "P2"), range(30, 40))])
    run(["report.py"])
    progress()
    print("Study complete", flush=True)


if __name__ == "__main__":
    setup()
    if sys.argv[1:] == ["status"]:
        progress()
    elif sys.argv[1:] in (["run"], ["wait"]):
        with open("work/study.lock", "a") as f:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            print("Checking benchmark and pilots", flush=True)
            prerequisites(sys.argv[1] == "wait")
            experiments()
    else:
        sys.exit("Usage: python overnight.py status | run | wait")
