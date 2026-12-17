import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def setup():
    os.chdir(Path(__file__).resolve().parent)
    Path("work").mkdir(exist_ok=True)
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[k] = "1"
    os.environ["MPLBACKEND"] = "Agg"


def low_power():
    if sys.platform != "darwin":
        return False
    s = subprocess.check_output(["pmset", "-g", "batt"], text=True)
    level = re.search(r"(\d+)%", s)
    return "Battery Power" in s and level and int(level[1]) < 30


def run(args):
    while low_power():
        print("Waiting for mains power", flush=True)
        time.sleep(120)
    if shutil.disk_usage(".").free < 2 * 1024**3:
        raise OSError("Less than 2 GiB free")
    print(time.strftime("%F %T"), *args, flush=True)
    subprocess.run([sys.executable, "-u", *map(str, args)], check=True)


def group(jobs, n=2):
    with ThreadPoolExecutor(n) as pool:
        batches(jobs, n, pool)


def batches(jobs, n, pool):
    for i in range(0, len(jobs), n):
        list(pool.map(run, jobs[i:i + n]))


if __name__ == "__main__":
    setup()
    from training import completed, SEEDS
    if not completed("hopper_random_seed3000"):
        run(["hopper.py", "random"])
    group([["hopper.py", m, s] for s in SEEDS for m in ("PPO", "A2C") if not completed(f"hopper_{m}_seed{s}")])
    run(["hopper_results.py"])
    print("Hopper complete")
