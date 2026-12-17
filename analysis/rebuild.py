"""Verify the stored records and regenerate the statistics, tables and TeX figures without models."""
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
RECORDS = ROOT / "replication"
OUT = ROOT / "work/rebuilt"
ASSETS = ("race", "hopper", "seeds", "pace", "interact", "probes", "table1", "table2", "table3", "table4")


def verify():
    entries = (RECORDS / "inputs.sha256").read_text().splitlines()
    for entry in entries:
        checksum, name = entry.split("  ", 1)
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != checksum:
            raise ValueError(f"Checksum mismatch for {name}")
    print(f"Verified {len(entries)} inputs", flush=True)


def settings(path):
    s = json.loads((RECORDS / path).read_text())["settings"]
    noise = re.search(r"sigma=\[([0-9.]+)", s["action_noise"])[1]
    return (", ".join(map(str, s["hidden"])), str(s["batch_size"]), f'{s["steps"]:,}', f"{float(noise):.2f}",
            f'{s["learning_starts"]:,}', str(s["learning_rate"]), f'{s["buffer_size"]:,}')


def tables():
    values = json.loads((OUT / "values.json").read_text())
    labels = ("Hidden units, ReLU", "Minibatch", "Steps per run", "Exploration noise", "Initial random steps",
              "Adam learning rate", "Replay capacity")
    a = settings("hopper/configs/hopper_TD3_seed0.json")
    b = settings("ski/configs/td3_P1_seed30.json")
    for p in (RECORDS / "hopper/configs").glob("hopper_[DT]*.json"):
        assert settings(p) == a
    for p in (RECORDS / "ski/configs").glob("td3_*.json"):
        assert settings(p) == b
    values["trainingrows"] = "\n".join(" & ".join(row) + r" \\" for row in zip(labels,a,b))
    for k in range(1,5):
        body = (RECORDS / f"table{k}.in").read_text()
        (OUT / f"table{k}.tex").write_text(re.sub(r"@@(\w+)@@",lambda m:values[m[1]],body))
    for key in ("diffC", "rhythmC", "interactionC", "misleadC", "safe60C"):
        print(key, values[key])


def rebuild():
    if not __debug__:
        raise RuntimeError("Run without Python optimisation to keep the integrity checks enabled")
    verify()
    for script in ("estimates.py", "charts.py"):
        subprocess.run([sys.executable, script], cwd=RECORDS, check=True)
    tables()
    subprocess.run([sys.executable, "sign_checks.py"], cwd=ROOT, check=True)
    subprocess.run([sys.executable, "frozen_report.py"], cwd=ROOT, check=True)
    subprocess.run([sys.executable, "reach_report.py"], cwd=ROOT, check=True)
    for script in ("recovery_report.py", "gate_report.py", "preview_report.py"):
        subprocess.run([sys.executable,script], cwd=ROOT, check=True)
    names = [name+".tex" for name in ASSETS] + ["values.json", "estimates.csv", "holdout.csv", "diagnostic.csv"]
    names += ["comparison.tex", "table5.tex", "table6.tex", "table7.tex", "outcomes.csv", "sensitivity.json", "resets.csv"]
    names += ["reliability.tex", "critics.tex", "table8.tex", "table9.tex", "table10.tex", "table11.tex",
              "fixed_seeds.csv", "fixed_means.csv", "fixed_contrasts.csv", "fixed_totals.json"]
    names += ["reach_counts.csv","reach_estimates.csv","reach_seeds.csv","reach_totals.json","example.csv",
              "reach.tex","failure_paths.tex","cue_curve.csv","cue_curve.tex","table12.tex"]
    names += ["recovery.json","recovery.tex","recovery_seeds.csv","grid.csv","benchmark.tex","gate_checks.json",
              "primary_pairs.tex","first_misses.tex","twins.tex","gap_counts.tex","single_error.tex","brake_example.tex"]
    names += ["views.tex", "completion.tex", "targets.tex", "cue_test.tex", "direction.tex", "direction_seeds.csv"]
    for name in names:
        if (OUT / name).read_bytes() != (RECORDS / "outputs" / name).read_bytes():
            raise ValueError(f"Recalculated file differs from the reference output: {name}")
    print(f"All {len(names)} regenerated outputs match. See {OUT}")


if __name__ == "__main__":
    rebuild()
