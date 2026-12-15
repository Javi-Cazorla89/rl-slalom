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
