"""Certify held-out layouts with admissible controls before scoring any learned policy."""
import csv
from pathlib import Path

from slalom import Slalom, course, probes, pursuit, GRIP

BANKS = ("standard", "rhythm", "ice", "fast")
PROBES = ("side", "mirror", "spacing")
PACES = (12., 10., 9., 11., 13.)
FIELDS = ("bank", "course", "seed", "pace", "reference_time", "rejections", "tight")
MANIFEST = Path("results/raw/courses.csv")


def conditions(bank, seed):
    if bank in PROBES:
        return dict(gates=probes(seed)[PROBES.index(bank)])
    layout = "standard" if bank == "standard" else "rhythm"
    return dict(gates=course(seed, layout), speed=17. if bank == "fast" else 14.,
                grip=9.5 if bank == "ice" else GRIP)


def certificate(env, seed, opt):
    """First admissible pace with a completed rollout, or None."""
    for pace in PACES:
        env.reset(seed=seed, options=opt)
        while True:
            _, _, done, _, info = env.step(pursuit(env, True, pace))
            if done:
                break
        if info["reason"] == "finish":
            return pace, info["seconds"]


def generate(n=200, pairs=100):
    env = Slalom()
    rows = []
    for group, start, count in [(("standard",), 100000, n), (BANKS[1:], 200000, n), (PROBES, 300000, pairs)]:
        seed, accepted, rejects = start, 0, 0
        while accepted < count:
            opts = [conditions(bank, seed) for bank in group]
            runs = [certificate(env, seed, opt) for opt in opts]
            if all(runs):
                for bank, opt, (pace, seconds) in zip(group, opts, runs):
                    g = opt["gates"]
                    # Summarise the turning demand independently of a policy's speed.
                    tight = max(abs(b[0] - a[0]) / (b[1] - a[1]) for a, b in zip(g, g[1:]))
                    rows.append((bank, accepted, seed, pace, seconds, rejects, tight))
                accepted += 1
                rejects = 0
            else:
                rejects += 1
            seed += 1
            if seed >= start + 100000:
                raise ValueError("Course bank exhausted")
    return rows


def read_courses():
    with MANIFEST.open() as f:
        rows = list(csv.DictReader(f))
    for bank in BANKS + PROBES:
        ids = [int(r["course"]) for r in rows if r["bank"] == bank]
        if ids != list(range(100 if bank in PROBES else 200)):
            raise ValueError(f"Incomplete course bank: {bank}")
    return rows


if __name__ == "__main__":
    if not MANIFEST.exists():
        rows = generate()
        MANIFEST.parent.mkdir(parents=True, exist_ok=True)
        with MANIFEST.open("x", newline="") as f:
            w = csv.writer(f)
            w.writerow(FIELDS)
            w.writerows(rows)
    for bank in BANKS + PROBES:
        rows = [r for r in read_courses() if r["bank"] == bank]
        print(bank, len(rows), "certified,", sum(int(r["rejections"]) for r in rows), "rejected")
