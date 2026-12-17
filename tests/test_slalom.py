from math import atan2, hypot, sqrt

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from courses import conditions, generate
from slalom import advance, crossing, Slalom, pursuit, course, probes, VIEWS, SLIDE, DRAG, GRAVITY, LIMIT


def test_free_fall():
    state = (0., 0., 0., 0.)
    for _ in range(100):
        state = advance(state, 0., 0., .01, slide=0., drag=0.)
    np.testing.assert_allclose(state, [0., GRAVITY / 2, 0., GRAVITY], atol=1e-10)


def test_drag():
    state = (0., 0., 0., 1.)
    for _ in range(10000):
        state = advance(state, 0., 0., .01)
    assert abs(state[3] - sqrt((GRAVITY - SLIDE) / DRAG)) < 0.02


def test_rotation_and_grip():
    for speed in [4., 17.]:
        state = (0., 0., 0., speed)
        for _ in range(1000):
            state = advance(state, 1., 0., .01, gravity=0., slide=0., drag=0.)
        assert abs(hypot(*state[2:]) - speed) < 1e-9
        v = advance((0., 0., 0., speed), 1., 0., .01, gravity=0., slide=0., drag=0.)
        assert atan2(v[2], v[3]) == pytest.approx(.01 * min(speed / 7, 13 / speed))
    v = advance((0., 0., 0., 17.), 1., 1., .01, gravity=0., slide=0., drag=0.)
    assert atan2(v[2], v[3]) < .01 * 13 / 17


@pytest.mark.parametrize("view", VIEWS)
def test_environment(view):
    check_env(Slalom(view), skip_render_check=True)


@pytest.mark.parametrize("view,other", [("P1", 1), ("P1", 2), ("Pbit", 2)])
def test_no_future_information(view, other):
    for seed in range(10):
        a, b = Slalom(view), Slalom(view)
        paths = probes(seed)
        u, _ = a.reset(seed=seed, options=dict(gates=paths[0]))
        v, _ = b.reset(seed=seed, options=dict(gates=paths[other]))
        while a.i == 0:
            np.testing.assert_array_equal(u, v)
            action = pursuit(a)
            u, r, done, _, info = a.step(action)
            v, s, _, _, _ = b.step(action)
            assert r == s
            if done:
                break


def test_cue():
    env = Slalom("Pbit")
    g = probes(8)[0]
    a, _ = env.reset(options=dict(gates=g))
    b, _ = env.reset(options=dict(gates=g, flip=True))
    assert np.flatnonzero(a != b).tolist() == [11]
    assert a[11] == -b[11]
    assert np.all(a[12:] == 0)


def test_gate_and_time():
    assert crossing((0., 0.), (2., 4.), (1., 1., .1)) == (.25, -.5)
    for x, reason in [(1.001, "miss"), (.999, "finish"), (1., "finish")]:
        env = Slalom()
        env.reset(options=dict(gates=[(x, .5, 1.)]))
        _, _, done, _, info = env.step([0., -1.])
        assert done and info["reason"] == reason
        assert env.time < .1 and env.state[1] == pytest.approx(.5)
    env.reset(options=dict(gates=[(5., .2, 1.), (0., .5, 1.)]))
    assert env.step([0., -1.])[4]["reason"] == "miss"
    env.reset(seed=42)
    env.steps = LIMIT - 1
    assert env.step([0., -1.])[4]["reason"] == "deadline"


def test_mirror():
    a, b = Slalom(), Slalom()
    g = course(55)
    a.reset(options=dict(gates=g))
    b.reset(options=dict(gates=[(-x, y, w) for x, y, w in g]))
    while True:
        u, v = pursuit(a, True)
        _, r, done, _, info = a.step([u, v])
        _, s, end, _, other = b.step([-u, v])
        assert done == end and r == s
        assert a.time == b.time and a.state[0] == -b.state[0]
        if done:
            assert info["reason"] == other["reason"] == "finish"
            break


def test_half_step():
    for seed in range(12):
        a, b = Slalom(), Slalom(substeps=20)
        opt = conditions("rhythm", 5000 + seed)
        a.reset(options=opt)
        b.reset(options=opt)
        while True:
            _, _, done, _, info = a.step(pursuit(a, True))
            _, _, end, _, other = b.step(pursuit(b, True))
            if done or end:
                assert a.i == b.i == 10 and abs(a.time - b.time) < .02
                break


def test_courses():
    rows = generate(4, 3)
    assert len(rows) == 25
    assert all(0 < row[4] <= 30 for row in rows)


def test_extracted_actor():
    from ski import make_skier, weights, command
    import torch
    torch.set_num_threads(1)
    agent = make_skier("P3", 42)
    obs = agent.get_env().reset()
    layers = weights(agent)
    np.testing.assert_allclose([command(layers, x) for x in obs], agent.predict(obs, deterministic=True)[0], atol=1e-6)
    agent.get_env().close()


def test_simple_failure_strategies():
    for seed in range(5000, 5020):
        scores = []
        for policy in ("preview", "straight", "brake", "spin", "weave"):
            env = Slalom()
            env.reset(seed=seed)
            total = 0.
            while True:
                if policy == "preview":
                    action = pursuit(env, True)
                elif policy == "weave":
                    action = [(-1.) ** (env.steps // 5), -1.]
                else:
                    action = {"straight": [0., -1.], "brake": [0., 1.], "spin": [1., -1.]}[policy]
                _, reward, done, _, info = env.step(action)
                total += reward
                if done:
                    break
            assert (info["reason"] == "finish") == (policy == "preview")
            scores.append(total)
        assert scores[0] > max(scores[1:])


def test_outside_and_backwards():
    for state in [(21.99, 0., 3., 12.), (0., 0., 0., -1.)]:
        env = Slalom()
        env.reset(seed=5010)
        env.state = state
        _, _, done, _, info = env.step([0., -1.])
        assert done and info["reason"] == "boundary" and env.i == 0
