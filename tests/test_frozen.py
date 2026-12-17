"""Checks for the evaluation-only extension."""
import numpy as np
import pytest

from frozen import AXES, PLAN, LAYOUTS, error_draws, replacement, spread, altered, race, jobs
from slalom import course, Slalom, EDGE


def test_new_banks():
    banks = [set(j+k for j in LAYOUTS) for k in (0, PLAN["standard_offset"], PLAN["donor_offset"])]
    assert len(set.union(*banks)) == 3*len(LAYOUTS)
    assert min(LAYOUTS) > 750399
    assert len(jobs("value")) == 60 and len(jobs("shape")) == 62


@pytest.mark.parametrize("axis", AXES)
def test_one_change(axis):
    for j in LAYOUTS:
        gates = course(j, "rhythm")
        a = np.asarray(gates)
        b, c = [np.asarray(spread(gates, axis, s)) for s in PLAN["scales"]]
        for x in (b,c):
            assert np.array_equal(a[0],x[0])
            assert (np.abs(x[:,0])+x[:,2] < EDGE).all()
            assert (np.diff(x[:,1]) > 0).all() and (x[:,2] > 0).all()
            assert np.array_equal(np.sign(np.diff(x[:,0])), np.sign(np.diff(a[:,0])))
            keep = [k for k in range(3) if k != AXES.index(axis)]
            np.testing.assert_array_equal(x[:,keep],a[:,keep])
        np.testing.assert_allclose((b+c)/2,a,atol=1e-12)
        assert not np.array_equal(b,c)


def test_errors_are_nested():
    u = np.array([error_draws(i) for i in LAYOUTS])
    assert u.shape == (len(LAYOUTS),9) and np.all(u < 1) and np.all(u >= 0)
    levels = np.asarray(PLAN["reliability"]) / 100
    correct = u[:,:,None] < levels
    assert np.all(correct[:,:,:-1] <= correct[:,:,1:])
    assert not correct[:,:,0].any() and correct[:,:,-1].all()


def test_identity_cue():
    actor = [(np.random.default_rng(42).normal(size=(2,18)), np.zeros(2))]
    gates = course(760000, "rhythm")
    sign = np.sign(np.diff(np.asarray(gates)[:,0]))
    for v in ("Pbit","P2"):
        env = Slalom(v)
        expected = race(env, actor, 760000, gates, 16)
        for change in [(11,sign)]+[replacement(gates,gates,a) for a in AXES]:
            if v == "P2" or change[0] == 11:
                assert altered(env,actor,760000,gates,16,change) == expected


def test_corrupt_rows():
    from frozen_report import load, check_rows
    from frozen import FIELDS, EXTRA
    d = load("value","P1",200)[FIELDS + EXTRA].copy()
    check_rows("value", d)
    with pytest.raises(ValueError, match="Unmatched"):
        check_rows("value", d.iloc[::-1])
    with pytest.raises(ValueError, match="Invalid descent"):
        check_rows("value", d.assign(q1=np.inf))
    with pytest.raises(ValueError, match="saturation"):
        check_rows("value", d.assign(steer_limit=d.steps+1))


def test_matched_matrix():
    import pandas as pd
    from frozen_report import matrix
    d = pd.DataFrame(dict(seed=[2,2,1,1],layout=[3,4,4,3],completion=[100,0,100,0]))
    assert np.array_equal(matrix(d,[3,4],[1,2]), [[0,100],[100,0]])
    with pytest.raises(ValueError, match="Incomplete"):
        matrix(d.iloc[1:],[3,4],[1,2])
    with pytest.raises(ValueError):
        matrix(pd.concat([d,d]),[3,4],[1,2])
