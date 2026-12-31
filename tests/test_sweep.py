"""
Tests for run_sweep.py

Run from the project folder with: pytest -v
"""

import numpy as np
import pytest

from data import collect
from env import GridWorld
from gate import true_paths
from models import make_model
from run_sweep import auroc, model_paths, sweep_one, true_randomness, wrong_labels, wrong_fraction


# ---- AUROC on cases where we know the answer -------------------------------
def test_auroc_perfect_separation():
    assert auroc([3,4,5], [0,1,2]) == 1.0

def test_auroc_reversed():
    assert auroc([0,1,2], [3,4,5]) ==0.0

def test_auroc_all_tied_is_half():
    assert auroc([1,1,1], [1,1]) == 0.5


def test_auroc_matches_brute_force():
    #compare rank formula with slow definition: check every (positive, negative) pair, count wins as 1 and ties as 0.5
    rng = np.random.default_rng(0)
    pos = rng.integers(0,5,size=40).astype(float)
    neg = rng.integers(0,5,size=30).astype(float)
    brute = np.mean([1.0 if a>b else 0.5 if a==b else 0.0 for a in pos for b in neg])
    assert auroc(pos, neg) ==pytest.approx(brute)

def test_auroc_empty_is_nan():
    assert np.isnan(auroc([],[1,2]))

# ---- Ground-truth labels ---------------------------------------------------
@pytest.fixture(scope="module")
def small_p03():
    data = collect(0.3, seed=0, n_starts=80)
    return data, {m: model_paths(make_model(m,0.3), data, 20) for m in ("correct","teleport","overconfident")}

def test_correct_model_is_never_labelled_wrong(small_p03):
    _, paths = small_p03
    assert not wrong_labels(paths["correct"],paths["correct"]).any()
                            
def test_buggy_models_are_wrong_on_some_windows_only(small_p03):
    _, paths = small_p03
    share = wrong_labels(paths["teleport"],paths["correct"]).mean()
    assert 0<share<1

def test_overconfident_is_never_wrong_at_p_zero():
    data = collect(0.0, seed=0, n_starts=80)
    c=model_paths(make_model("correct",0.0),data,10)
    o=model_paths(make_model("overconfident",0.0),data,10)
    assert not wrong_labels(o,c).any()

def test_true_randomness_is_zero_without_randomness():
    data = collect(0.0, seed=0, n_starts=50)
    truth = true_paths(GridWorld(p=0.0),data, n_seeds=10)
    assert true_randomness(truth).max()==0.0


# ---- The sweep itself, on a tiny dataset -----------------------------------
def _get(rows, **match):
    return [r["value"] for r in rows if all(r[k]==v for k,v in match.items())]

def test_sweep_at_p_zero_has_no_false_alarms_and_perfect_auroc():
    rows = sweep_one(0.0, 0, collect(0.0, seed=0, n_starts=150), n_oracle=10)
    assert all(v==0.0 for v in _get(rows, model="correct", measure="false_alarm_rate"))
    assert _get(rows, metric="mean_step", model="all_buggy", measure="auroc")==[1.0]

def test_sweep_shows_false_alarms_with_randomness():
    rows = sweep_one(0.5,0,collect(0.5, seed=0, n_starts=150), n_oracle=10)
    fa=_get(rows, metric="any", threshold=0.0, model="correct", measure="false_alarm_rate")
    assert fa[0]>0.5

def test_wrong_fraction_is_zero_for_correct_and_consistent_with_labels(small_p03):
    _, paths = small_p03
    assert wrong_fraction(paths["correct"],paths["correct"]).max() == 0.0
    frac = wrong_fraction(paths["teleport"],paths["correct"])
    labels = wrong_labels(paths["teleport"],paths["correct"])
    #"wrong at all" must mean exactly "wrong in at least 1 replay"
    assert np.array_equal(frac>0, labels)
    assert ((0<=frac) & (frac<=1)).all()