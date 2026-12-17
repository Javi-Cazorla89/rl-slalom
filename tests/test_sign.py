"""The planned input changes, matched courses and frozen steering."""
import numpy as np
import pytest

from sign_eval import DESIGN, STARTS, VIEWS, SEEDS, members, race
from slalom import Slalom, course, probes


def test_new_triples():
    assert len(set(members())) == 60 and len(SEEDS) == 20
    assert min(SEEDS) >= 200 and len(STARTS) == 400
    assert DESIGN["brakes"] == [0, 12, 16]
    for i in SEEDS:
        envs = [Slalom(view, 8*i) for view in VIEWS]
        for j in range(2):
            for env in envs:
                env.reset()
            assert len({env.course_seed for env in envs}) == 1
            assert envs[0].gates == envs[1].gates == envs[2].gates
            assert envs[0].course_seed not in STARTS


@pytest.mark.parametrize("seed", [910000, 910001])
def test_direction_only(seed):
    a, b, far = probes(seed)
    x, y, w = a[1]
    varied = [a[0], (x + np.sign(x-a[0][0]), y+3, w-.4)]
    def obs(view, gates):
        return Slalom(view).reset(seed=seed, options=dict(gates=gates))[0]
    p1, bit, p2 = [obs(v, a) for v in VIEWS]
    np.testing.assert_array_equal(p1, obs("P1", b))
    np.testing.assert_array_equal(p1[:11], bit[:11])
    np.testing.assert_array_equal(bit[:12], p2[:12])
    assert np.count_nonzero(bit[12:]) == 0 and not p1[11:].any()
    assert bit[11] == -obs("Pbit", b)[11] and abs(bit[11]) == 1
    for g in [far, varied]:
        np.testing.assert_array_equal(bit, obs("Pbit", g))
        assert not np.array_equal(p2, obs("P2", g))
    assert not obs("Pbit", a[:1])[11:].any()


def test_brake_replacement():
    w = np.zeros((2,18), dtype=np.float32)
    a = [(w, np.asarray([.1,-.8]))]
    b = [(w, np.asarray([.1,.8]))]
    gates = course(919191, "rhythm")
    def score(actor, pace):
        return race(Slalom("Pbit"), actor, 919191, gates, pace)
    for p in (12,16):
        assert score(a,p) == score(b,p)
    assert score(a,0) != score(b,0)


@pytest.mark.training
def test_complete_study(tmp_path, monkeypatch):
    """Run a tiny cohort outside the experiment and check that all pairings survive."""
    import json
    from pathlib import Path
    from shutil import copyfile
    import sign_eval as ev
    import sign_report as report
    import sign_td3 as learner
    from training import completed
    for f in ev.FILES:
        copyfile(f, tmp_path / f)
    monkeypatch.chdir(tmp_path)
    for m in (ev, report):
        monkeypatch.setattr(m, "SEEDS", [910,911])
        monkeypatch.setattr(m, "STARTS", range(925000,925004))
    monkeypatch.setitem(ev.DESIGN, "steps", 1100)
    monkeypatch.setitem(ev.DESIGN, "seeds", ev.SEEDS)
    monkeypatch.setitem(ev.DESIGN, "layouts", len(ev.STARTS))
    monkeypatch.setitem(ev.DESIGN, "first_layout", ev.STARTS.start)
    monkeypatch.setattr(learner, "BUDGET", 1100)
    Path("sign_design.json").write_text(json.dumps(ev.DESIGN))
    with pytest.raises(ValueError, match="Missing training"):
        report.report()
    for v,i in ev.members():
        learner.train(v,i)
        name = ev.verified(v,i)
        assert completed(f"sign_{v}_seed{i}") == name
        assert ev.config(name)["settings"]["threads"] == 1
    with pytest.raises(FileExistsError):
        learner.train("Pbit",910)
    for v,i in ev.tests():
        ev.score(v,i)
    report.report()
    d = json.loads(Path("tables/sign_values.json").read_text())
    assert d["episodes"] == 4*(2*3*3+2*2)
    assert d["P2_P1_16"]["mean"] == pytest.approx(d["P2_Pbit_16"]["mean"] + d["Pbit_P1_16"]["mean"])
    assert Path("tables/sign_seeds.tex").is_file()
    assert d["interaction"]["mean"] == pytest.approx(d["P2_P1_16"]["mean"] - d["P2_P1_12"]["mean"])
    monkeypatch.setattr(report, "STARTS", range(925000,925005))
    with pytest.raises(ValueError, match="Unmatched"):
        report.read("Pbit",910)


def test_paired_sensitivity():
    from sign_checks import sensitivity
    x = np.array([[0, -100], [100, 100], [100, -100], [0, -100]], dtype=float)
    d = sensitivity(x)
    assert (d["wins"], d["ties"], d["losses"]) == (1, 1, 2)
    assert d["median"] == -25
    leave = [np.delete(x, i, axis=0).mean() for i in range(len(x))]
    assert (d["omit_min"], d["omit_max"]) == (min(leave), max(leave))
