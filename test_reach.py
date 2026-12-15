"""Test the first-turn diagnostic without learning any weights."""
import numpy as np
import pytest

from reach import replay, margin
from sign_eval import race
from slalom import Slalom, course


def test_margin():
    # A one-second gap gives 6.5 m of lateral travel at full grip.
    a = (0.,0.,1.,14.,0.)
    assert margin(*a,(8.,14.,.5)) == 0
    assert margin(*a,(8.,14.,.5),False) == -1
    assert margin(*a,(8.,14.,.6)) > 0
    assert margin(0,0,1,14,1,(8,14,.5)) < 0
    assert margin(0,0,-1,14,0,(-8,14,.5)) == 0
    assert np.isclose(margin(0,0,0,7,0,(0,7,1)),4.5)


@pytest.mark.parametrize("pace", [0,12,16])
def test_replay(pace):
    env = Slalom("P1")
    actor = [(np.zeros((2,18)),np.array([0.,-2.]))]
    gates = [(0.,20.,2.),(3.,35.,2.)]
    for g in (gates,course(750000,"rhythm")):
        path = []
        expected = race(env,actor,750000,g,pace)
        row, state = replay(env,actor,750000,g,pace,path)
        assert row[2:] == expected
        assert path[0][0] == 0 and len(path) == row[6]+1
        if row[4]:
            assert state[2:7] == next(r[:-1] for r in path if r[-1]==1)
        else:
            assert state is None


def test_ratio():
    from reach_report import ratio
    a = np.array([[1.,1.],[2.,0.],[0.,2.]])
    b = np.array([[1.,1.],[0.,2.],[2.,0.]])
    num = np.array([[1,0],[0,0]])
    den = np.array([[1,1],[0,1]])
    m,x = ratio(num,den,(a,b))
    assert m == 1/3 and x[0] == m and x[1] == 0 and np.isnan(x[2])


def test_resampling():
    from reach_report import ratio, weights
    from report import crossed
    x = np.random.default_rng(42).integers(0,2,size=(20,400))
    m,draws = ratio(x,np.ones_like(x),weights())
    assert m == x.mean()
    np.testing.assert_allclose(np.percentile(draws,[2.5,97.5]),crossed(x))


def test_empty_first_passage():
    from reach_report import recover
    d, path, _ = recover("P2",212)
    assert len(d)==1200 and not d.gates.any()
    assert d.t.isna().all()
    assert path.t.iloc[-1]==30 and not path.passed.any()


def test_replay_preparation(tmp_path, monkeypatch):
    import retrain
    work = tmp_path / "rerun"
    for key, path in [("RUN",work),("REPLICATION",work/"replication"),("HOPPER",work/"replication/hopper"),
                      ("SKI",work/"replication/ski")]:
        monkeypatch.setattr(retrain,key,path)
    retrain.prepare()
    retrain.prepare()
    for name in ("reach.py","reach_report.py","reach_charts.py","reach_design.json","frozen_report.py"):
        assert (work/name).read_bytes()==(retrain.ROOT/name).read_bytes()
    assert not (work/"models").exists()
