"""Check the frozen-controller interventions against ordinary rollouts."""
import numpy as np

from brake_check import trial
from courses import conditions
from evaluate import race
from pace_holdout import trial as check
from slalom import course, Slalom, pursuit
from spacing_check import layouts, score


def test_paired_layouts():
    for seed in range(610000, 610020):
        a, b, c, d = [np.asarray(g) for _, _, g in layouts(seed)]
        for long, short in [(a, b), (c, d)]:
            np.testing.assert_array_equal(long[:, [0, 2]], short[:, [0, 2]])
            np.testing.assert_allclose(np.diff(long[:, 1]) - np.diff(short[:, 1]), [7, 7, 0] * 3, atol=1e-10)
        np.testing.assert_array_equal(a[:, 1:], c[:, 1:])
        np.testing.assert_allclose(abs(np.diff(a[:, 0])), abs(np.diff(c[:, 0])), atol=1e-10)


def test_same_brake():
    for v in (9., 12., 15., 18.):
        env = Slalom()
        env.reset(seed=30, options=dict(speed=v))
        assert pursuit(env, True, 14)[1] == pursuit(env, False, 14)[1]
        assert pursuit(env, True, 14)[0] == pursuit(env, True, 12)[0]


def test_unmodified_commands():
    seed = 620004
    gates = course(seed, "rhythm")
    layers = [(np.zeros((2, 18)), np.asarray([.25, -.6]))]
    for v, actor, pace in [("P2", layers, "own"), ("lookahead", None, 12)]:
        result, _ = race(v, actor, "rhythm", seed)
        a = check(v, actor, seed, conditions("rhythm", seed), pace)
        assert a == [result[2], result[5], result[3], result[1]]
        b = trial(gates, seed, actor, "PPO" if actor else "rule", "PPO" if actor else 12)
        assert b[2:6] == a
        if actor:
            assert score(v, actor, seed, gates, pace)[:4] == a
