"""Tests for the follow-up, including a short study in temporary storage."""
from pathlib import Path
from shutil import copyfile

import numpy as np
import pytest

import follow_eval as ev
import follow_ski as ski
from slalom import Slalom, pursuit, course
from training import completed


def test_training_streams():
    envs = {arm: ski.FollowSlalom(arm, 800) for arm in ski.ARMS}
    for i in range(16):
        obs = {k: env.reset()[0] for k, env in envs.items()}
        assert len({e.course_seed for e in envs.values()}) == 1
        assert envs["base2"].gates == course(2800000000 + i)
        for k, e in envs.items():
            if k.startswith("base"):
                continue
            assert e.gates == envs["mix2"].gates
        assert envs["randBlind"].grip == envs["randSeen"].grip
        assert 9.5 <= envs["randBlind"].grip <= 13
        np.testing.assert_array_equal(obs["randBlind"], obs["mix2"])
        np.testing.assert_array_equal(obs["randBlind"][:-1], obs["randSeen"][:-1])
        assert obs["randSeen"][-1] == pytest.approx(envs["randSeen"].grip / 13)
        assert obs["fixedSeen"][-1] == 1 and obs["mix2"][-1] == 0
    assert 0 < envs["mix2"].short_count < 16


def test_feedback_step():
    env = ski.FollowSlalom("pace2")
    ref = Slalom("P2")
    opt = ev.options("ice", 42)
    env.reset(seed=42, options=opt)
    ref.reset(seed=42, options=opt)
    for a in [-1., 0., 1., .4, -.4]:
        b = pursuit(ref, False, 15 + 5*a)[1]
        assert ski.feedback(ref.state[3], 15 + 5*a) == pytest.approx(b, abs=1e-6)
        env.step([.2, a])
        ref.step([.2, b])
        np.testing.assert_allclose(env.state, ref.state, atol=1e-6)


def test_hand_information():
    env = ski.FollowSlalom("mix2")
    opt = ev.options("ice", 42)
    obs, _ = env.reset(seed=42, options=opt)
    true = ev.controls(env, obs, None, "geometryTrue", 16)
    nominal = ev.controls(env, obs, None, "geometry", 16)
    assert env.grip == 9.5 and nominal[1:] == true[1:]
    assert abs(true[0]) >= abs(nominal[0])
    x, y, _ = env.gates[0]
    a, b, _ = env.gates[1]
    assert true[2] == pytest.approx(max(10., 18 - 16 * abs(a-x)/(b-y)))
    env.gates = env.gates[:2]
    assert nominal == ev.controls(env, obs, None, "geometry", 16)


@pytest.mark.training
def test_follow_study(tmp_path, monkeypatch):
    for name in ev.sources():
        copyfile(name, tmp_path / name)
    monkeypatch.chdir(tmp_path)
    for name, value in [("SEEDS", range(100, 101)), ("DEV", range(710000, 710002)),
                        ("TEST", range(700000, 700003)), ("PROBE", range(720000, 720002))]:
        monkeypatch.setattr(ev, name, value)
    for arm in ski.ARMS:
        name = ski.train(arm, 100, check=True)
        s = ski.config(name)
        assert s["steps_done"] == 2048 and min(s["episodes_by_stream"]) > 0
        assert s["threads"] == 1
        row = np.genfromtxt(ski.RAW / (name + ".csv"), names=True, delimiter=",")
        assert np.isfinite(row["mean_ep_reward"]) and 0 < row["mean_ep_length"] <= ski.LIMIT
        if arm == "pace2":
            from stable_baselines3 import PPO
            model = PPO.load(ski.MODELS / (name + ".zip"), device="cpu")
            assert model.ep_info_buffer.maxlen == s["monitor_window"]
            for col, key in [("mean_ep_reward", "r"), ("mean_ep_length", "l")]:
                assert row[col] == pytest.approx(np.mean([ep[key] for ep in model.ep_info_buffer]))
            env = ski.FollowSlalom(arm)
            obs, _ = env.reset(seed=44, options=ev.options("rhythm", 44))
            action = model.predict(obs, deterministic=True)[0]
            np.testing.assert_allclose(ev.command(ev.load_actor(name), obs), action, atol=1e-6)
    with pytest.raises(ValueError, match="development choice"):
        ev.record("test", "rules", 0, True)
    for arm, i in ev.members("dev"):
        ev.record("dev", arm, i, True)
    choices = ev.select(True)
    assert all(choices[k] in values for k, values in ev.GRID.items())
    for arm, i in ev.members("test"):
        ev.record("test", arm, i, True)
        assert completed(f"tiny_test_{arm}_seed{i}")
    from follow_report import report
    report(check=True)
    assert Path("tables/follow_main.md").exists()
    assert Path("figures/follow_spacing_grip.pdf").exists()


def test_queue_resumption(tmp_path, monkeypatch):
    import follow_queue as queue
    from training import new_attempt, save_config
    monkeypatch.chdir(tmp_path)
    with open("lock", "a") as first, open("lock", "a") as second:
        assert queue.claim(first) and not queue.claim(second)
    assert len(list(queue.training_jobs())) == 240
    name = new_attempt("follow_mix1_seed100")
    Path("results/raw", name + ".csv").touch()
    retry = new_attempt(name)
    assert retry != name
    save_config("PPO", 100, dict(folder=".", name=retry, status="complete"), 0., "test")
    assert queue.pending("train", [("mix1", 100), ("mix1", 101)]) == [("mix1", 101)]
    assert len(list(ev.members("dev"))) == 41 and len(list(ev.members("test"))) == 241
