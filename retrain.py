"""Recreate the earlier experiments in an isolated folder, separately from the evidence snapshot."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from training import completed

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "work/retrain"
REPLICATION = RUN / "replication"
HOPPER = REPLICATION / "hopper"
SKI = REPLICATION / "ski"


def copy(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if target.read_bytes() != source.read_bytes():
            raise ValueError(f"Different source in {target}")
    else:
        shutil.copyfile(source, target)


def prepare():
    for name in ("td3.py", "slalom.py", "ski.py", "evaluate.py", "courses.py", "validation.py", "report.py",
                 "analysis.py", "training.py", "PROTOCOL.md"):
        copy(ROOT / name, SKI / name)
        copy(ROOT / name, RUN / name)
    for name in ("sign_design.json","sign_queue.py","sign_eval.py","sign_td3.py","sign_report.py","jobs.py",
                 "sign_checks.py","frozen.py","frozen_report.py","frozen_design.json",
                 "reach.py","reach_design.json","reach_report.py","reach_charts.py",
                 "recovery.py","recovery_design.json","recovery_report.py"):
        copy(ROOT / name, RUN / name)
    for name in ("hopper.py","training.py"):
        copy(ROOT / "replication/hopper" / name, HOPPER / name)
    for name in ("diagnostic.py", "holdout.py"):
        copy(ROOT / "replication" / name, SKI / "work/paper" / name)
        copy(ROOT / "replication" / name, REPLICATION / name)
    for name in ("estimates.py", "charts.py"):
        copy(ROOT / "replication" / name, REPLICATION / name)
    source = ROOT / "replication/holdout/configs/holdout_P1_seed30.json"
    plan = SKI / "work/paper/holdout-design.txt"
    text = json.loads(source.read_text())["settings"]["test_schedule"]
    if not plan.exists():
        plan.write_text(text)
    assert plan.read_text() == text
    for name in ("diagnostic","holdout"):
        folder = SKI / "work/paper" / name
        folder.mkdir(exist_ok=True)
        link = REPLICATION / name
        if not link.exists():
            link.symlink_to(folder.relative_to(REPLICATION), target_is_directory=True)
        assert link.resolve() == folder.resolve()


def run(root, *args):
    env = dict(os.environ, PYTHONPATH=str(root), OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    print(*args, flush=True)
    subprocess.run([sys.executable, "-u", *map(str,args)], cwd=root, env=env, check=True)


def hopper():
    if not completed("hopper_random_seed3000", HOPPER):
        run(HOPPER,"hopper.py","random")
    for seed in range(5):
        for method in ("TD3","DDPG"):
            if not completed(f"hopper_{method}_seed{seed}",HOPPER):
                run(HOPPER,"hopper.py",method,seed)


def slalom():
    run(SKI,"courses.py")
    run(SKI,"validation.py")
    for v in ("pursuit","lookahead","random"):
        if not completed(f"eval_{v}_seed0",SKI):
            run(SKI,"evaluate.py",v,0)
    for seed in range(30,40):
        for v in ("P1","P2"):
            if not completed(f"td3_{v}_seed{seed}",SKI):
                run(SKI,"td3.py",v,seed)
    for seed in range(30,40):
        for v in ("P1","P2"):
            if not completed(f"cross_{v}_seed{seed}",SKI):
                run(SKI,"evaluate.py",v,seed,"td3")
    for script in ("diagnostic","holdout"):
        run(SKI,f"work/paper/{script}.py")


if __name__=="__main__":
    if sys.argv[1:] not in (["prepare"],["hopper"],["slalom"],["direction"],["summarise"],["frozen"],["reach"],["recovery"]):
        sys.exit("Usage: python retrain.py prepare | hopper | slalom | direction | summarise | frozen | reach | recovery")
    prepare()
    if sys.argv[1]=="hopper":
        hopper()
    elif sys.argv[1]=="slalom":
        slalom()
    elif sys.argv[1]=="direction":
        run(RUN,"sign_queue.py","run")
    elif sys.argv[1]=="frozen":
        for stage in ("value","noise","shape","decoy"):
            run(RUN,"frozen.py",stage)
        run(RUN,"frozen_report.py")
    elif sys.argv[1]=="reach":
        run(RUN,"reach.py")
        run(RUN,"reach_report.py")
    elif sys.argv[1]=="recovery":
        run(RUN,"recovery.py")
        run(RUN,"recovery_report.py")
    elif sys.argv[1]=="summarise":
        run(REPLICATION,"estimates.py")
        run(REPLICATION,"charts.py")
    print("Working folder",RUN)
