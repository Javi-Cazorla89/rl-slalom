"""Portable race replays from local policies on extra demonstration courses."""
import json
from pathlib import Path

import torch

from evaluate import load_actor, race
from courses import conditions
from slalom import VIEWS
from training import completed


def build():
    torch.set_num_threads(1)
    final = all(completed(f"ski_{v}_seed{i}") for i in range(20) for v in VIEWS)
    prefix, seed = ("ski", 0) if final else ("pilot", 70)
    policies = {v: load_actor(completed(f"{prefix}_{v}_seed{seed}")) for v in VIEWS}
    policies.update(pursuit=None, lookahead=None)
    data = dict(stage=prefix, seed=seed, courses=[])
    for i in range(24):
        start = 800000 + i
        item = {}
        for bank in ("standard", "rhythm", "ice", "fast"):
            opt = conditions(bank, start)
            d = {"gates": opt["gates"]}
            for view, actor in policies.items():
                score, trace = race(view, actor, bank, start, trace=True)
                d[view] = dict(reason=score[5], path=[[round(float(x), 4) for x in row] for row in trace])
            item[bank] = d
        data["courses"].append(item)
    html = Path("viewer.html").read_text().replace("/*DATA*/null", json.dumps(data, separators=(",",":")))
    Path("work").mkdir(exist_ok=True)
    file = Path("work/Slalom.html")
    file.write_text(html)
    print(file.resolve(), prefix, seed)


if __name__ == "__main__":
    build()
