"""
Tests for gate.py
Run from the project folder with : pytest -v
"""

import numpy as np
import pytest

from data import collect
from env import GridWorld
from gate import (discrepancy, flag, oracle_gate_scores, path_tv, single_reference_scores, true_paths)
from models import make_model

@pytest.fixture(scope="module")
def data_p0():
    return collect(0.0, seed=0, n_starts=150)

@pytest.fixture(scope="module")
def data_p05():
    return collect(0.5, seed=0, n_starts=150)

def test_discrepancy_on_hand_made_paths():
    real = np.array([[1,1],[2,1],[3,1]])
    same = real.copy()
    off = np.array([[1,1],[1,2],[1,3]]) #step 1: 2 apart, step 2: 4 apart
    assert discrepancy(same, real, "mean_step")==0.0
    assert discrepancy(off, real, "mean_step")==3.0 #(2+4)/2
    assert discrepancy(off, real, "final")==4.0
    assert discrepancy(off,real,"any")==1.0
    assert discrepancy(same, real, "any")==0.0

def test_correct_model_never_flagged_without_randomness(data_p0):
    #with p=0 the correct model reproduces every real path exactly.
    scores = single_reference_scores(make_model("correct", 0.0), data_p0, metric="any")
    assert scores.sum()==0

def test_overconfident_equals_correct_at_p_zero(data_p0):
    #at p=0, "ignoring the ice" is not an error. so the scores must match
    a = single_reference_scores(make_model("correct",0.0),data_p0)
    b = single_reference_scores(make_model("overconfident",0.0), data_p0)
    assert np.array_equal(a, b)

def test_structural_bugs_get_caught_at_p_zero(data_p0):
    #without randomness, every divergence is a real model error, so buggy
    #models should e flagged on at least some windows (where the bug is hit).
    for name in ("missing_wall","teleport"):
        scores = single_reference_scores(make_model(name, 0.0), data_p0, metric="any")
        assert 0 < scores.mean() < 1

def test_correct_model_gets_false_alarms_with_randomness(data_p05):
    #the heart of H1, as a sanity check: at p=0.5, a perfectly correct model
    #is still flagged on many windows by the strict "any divergence" gate.
    scores = single_reference_scores(make_model("correct", 0.5), data_p05, metric="any")
    assert scores.mean() > 0.3

def test_scores_are_reproducible(data_p05):
    a = single_reference_scores(make_model("correct",0.5), data_p05)
    b = single_reference_scores(make_model("correct", 0.5), data_p05)
    assert np.array_equal(a,b)

def test_flag_uses_strictly_greater():
    assert flag(np.array([0.0,0.5,1.0]), 0.5).tolist() == [False, False, True]

def test_path_tv_basics():
    paths = np.array([[[1,1],[2,1]],[[1,1],[1,2]]]) #2paths, H=1
    assert path_tv(paths, paths)==0.0
    other = np.array([[[1,1],[3,3]],[[1,1],[3,3]]])
    assert path_tv(paths, other)==1.0

def test_oracle_gate_is_zero_for_correct_model_at_p_zero(data_p0):
    sub = {k: (v[:30] if np.ndim(v) else v) for k, v in data_p0.items()} #1st 30 windoes
    truth = true_paths(GridWorld(p=0.0), sub, n_seeds=10)
    scores = oracle_gate_scores(make_model("correct", 0.0), sub, truth, n_seeds=10)
    assert scores.max() == 0.0

def test_oracle_gate_ranks_buggy_above_correct(data_p05):
    #with randomness, the oracle gate should still see the buggy models as
    #further from the truth than the correct model, on average.
    sub = {k: (v[:60] if np.ndim(v) else v) for k, v in data_p05.items()} 
    truth = true_paths(GridWorld(p=0.5), sub)
    correct = oracle_gate_scores(make_model("correct", 0.5), sub, truth).mean()
    for name in ("missing_wall","teleport","overconfident"):
        assert oracle_gate_scores(make_model(name, 0.5),sub, truth).mean() > correct