"""Exercise training and scoring in a separate, short-lived study."""
from pathlib import Path
from shutil import copyfile

import numpy as np
import pandas as pd
import pytest

import courses
import evaluate
import report
import ski
import td3
from training import completed


@pytest.mark.training
def test_study(tmp_path, monkeypatch):
    from stable_baselines3 import PPO, TD3
    for name in ("ski.py", "slalom.py", "td3.py", "evaluate.py", "PROTOCOL.md"):
        copyfile(name, tmp_path / name)
    monkeypatch.chdir(tmp_path)
    copyfile("PROTOCOL.md", "DEVELOPMENT.md")
    for v in ski.VIEWS:
        ski.train_and_test(v, 42, check=True)
    td3.train("P1", 42, check=True)
    state, _ = ski.Slalom("P1").reset(seed=10)
    for algo, stage, act in [(PPO, "check", ski.command), (TD3, "checktd3", evaluate.td3_action)]:
        name = completed(f"{stage}_P1_seed42")
        model = algo.load(ski.MODELS / (name + ".zip"), device="cpu")
        expected, _ = model.predict(state, deterministic=True)
        np.testing.assert_allclose(act(evaluate.load_actor(name), state), expected, atol=1e-6)

    manifest = pd.DataFrame(courses.generate(2, 2), columns=courses.FIELDS)
    manifest.to_csv(courses.MANIFEST, index=False)
    monkeypatch.setattr(evaluate, "read_courses", lambda: manifest.to_dict("records"))
    monkeypatch.setattr(evaluate, "completed", lambda n: completed(n.replace("ski_", "check_").replace("td3_", "checktd3_")))
    for v in ski.VIEWS + evaluate.REFERENCES:
        evaluate.score(v, 42)
    evaluate.score("P1", 42, td3=True)
    assert len(report.read_run("cross", "P1", 42, manifest)) == len(manifest)
    df = pd.concat([report.read_run("eval", v, 42, manifest) for v in ski.VIEWS], ignore_index=True)
    report.comparisons(df, "eval", manifest)
    report.probes_table(df, ski.VIEWS, "eval")
    report.figures(df, ski.VIEWS, "eval")
    from diagnostics import approach, difficulty, baselines
    approach(42)
    difficulty(df, manifest)
    baselines(pd.concat([report.read_run("eval", v, 42, manifest) for v in evaluate.REFERENCES]))
    assert Path("tables/eval_primary.md").exists()
    assert Path("figures/cue_reliability.pdf").exists()
