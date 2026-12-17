"""Checks on the paired design with synthetic actions only."""
import numpy as np

from recovery import PLAN, GRID, ORIGINAL, layouts, first_pair, twins, steer, reference, select
from sign_eval import race
from slalom import Slalom, pursuit, course


def test_new_banks():
    banks = [set(layouts(k)) for k in ("validation","benchmark","recovery")]
    assert len(set.union(*banks)) == sum(map(len,banks))
    assert len(GRID) == len(set(GRID)) == 96
    assert min(set.union(*banks)) > 800239


def test_twins():
    a = course(120,"rhythm")
    b = twins(a)
    assert a[0] == b[0]
    np.testing.assert_allclose(np.array(b)[1:] - a[1:], np.tile([0,7,0],(9,1)), atol=1e-12)
    w = np.zeros((2,18))
    w[0,11] = .25
    actor = [(w,np.zeros(2))]
    for view in ("P1","Pbit"):
        env = Slalom(view)
        for rev in (0,1):
            pairs = []
            for gates in (a,b):
                path = []
                first_pair(env,actor,120,gates,16,rev,path)
                pairs.append([row for row in path if row[-1]==0])
            assert pairs[0] == pairs[1]
            if not rev:
                prev = pairs
            else:
                assert (prev == pairs) == (view == "P1")


def test_original_steering():
    env = Slalom("lookahead")
    for start in range(20):
        gates = course(start,PLAN["bank"])
        assert reference(env,start,gates,ORIGINAL) == race(env,None,start,gates,16)
        env.reset(seed=start, options=dict(gates=gates))
        for k in GRID:
            assert steer(env,k,16)[1] == pursuit(env,False,16)[1]


def test_ties():
    rows = [[0,k,int(k<3),"",10,10. if k else 11.] for k in range(len(GRID))]
    assert select(rows) == 1


def test_first_flip_expires():
    env = Slalom("Pbit")
    gates = course(120,"rhythm")
    obs, _ = env.reset(seed=120,options=dict(gates=gates,flip=True))
    assert obs[11] == -np.sign(gates[1][0]-gates[0][0])
    env.i = 1
    assert env.observe()[11] == np.sign(gates[2][0]-gates[1][0])


def test_pair_contrast():
    from recovery_report import matrix, interval
    import pandas as pd
    d = pd.DataFrame(dict(seed=[2,1,1,2],layout=[7,8,7,8],passed=[1,1,2,2]))
    x = matrix(d,"passed")
    assert x.tolist() == [[2.,1.],[1.,2.]]
    assert interval(x-x) == [0.,0.,0.]
    assert interval(x-np.zeros_like(x)) == [1.5,1.,2.]
