"""Run or resume all matched TD3 triples, evaluate the complete cohort and report."""
from contextlib import ExitStack
import fcntl
from pathlib import Path
import subprocess
import sys
import time

from jobs import setup, run, group

if __name__ == "__main__":
    setup()

from sign_eval import DESIGN, SEEDS, VIEWS, config, members, tests, verified, hashes
from training import completed


def pending(stage, runs):
    return [(v, i) for v, i in runs if not completed(f"{stage}_{v}_seed{i}")]


def progress():
    remaining = pending("sign", members())
    left = pending("sign_eval", tests())
    print(f"TD3 training   {len(members())-len(remaining)}/{len(members())}")
    for v in VIEWS:
        print(f"  {v:6s} {len(SEEDS)-sum(a == v for a, _ in remaining)}/{len(SEEDS)}")
    for v, i in remaining:
        files = list(Path("results/raw").glob(f"sign_{v}_seed{i}*.csv"))
        if files:
            p = max(files, key=lambda x: x.stat().st_mtime)
            last = p.read_text().splitlines()[-1:]
            print("  Latest record", p.stem, *last, "(steps, seconds, resets)")
    print(f"Evaluation     {len(tests())-len(left)}/{len(tests())}")
    print("Report", "ready" if not left and Path("tables/sign_primary.md").exists() else "pending")


def retry(jobs):
    # A failed batch may have completed siblings. Never overwrite a completed run.
    for attempt in range(2):
        try:
            group(jobs, n=3)
            return
        except subprocess.CalledProcessError:
            if attempt:
                raise
            time.sleep(10)
            stage = "sign" if jobs[0][0] == "sign_td3.py" else "sign_eval"
            jobs = [job for job in jobs if not completed(f"{stage}_{job[1]}_seed{job[2]}")]


def study():
    start = hashes()
    print(time.strftime("%F %T"), "Design", start["sign_design.json"], flush=True)
    for v, i in members():
        if completed(f"sign_{v}_seed{i}"):
            verified(v, i)
    progress()
    for i in SEEDS:
        if hashes() != start:
            raise ValueError("Study files changed after launch")
        retry([["sign_td3.py", v, i] for v in VIEWS if not completed(f"sign_{v}_seed{i}")])
        for v in VIEWS:
            verified(v, i)
    if hashes() != start:
        raise ValueError("Study files changed during training")
    print(time.strftime("%F %T"), "Frozen evaluation", flush=True)
    retry([["sign_eval.py", v, i] for v, i in pending("sign_eval", tests())])
    if pending("sign_eval", tests()):
        raise RuntimeError("Missing tests")
    run(["sign_report.py"])
    progress()
    print(time.strftime("%F %T"), "TD3 direction study complete", flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["status"]:
        progress()
    elif sys.argv[1:] in ([], ["run"]):
        with ExitStack() as stack:
            for name in ("sign", "follow", "study"):
                f = stack.enter_context(open(f"work/{name}.lock", "a"))
                try:
                    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    sys.exit("A training queue is already running")
            study()
    else:
        sys.exit("Usage: python sign_queue.py run | status")
