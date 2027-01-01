"""
Tests for cloud.py and run_h2.py

Run from the project folder with: pytest -v
"""

import numpy as np

import pytest
from cloud import (calib_test_split, cloud_scores, cloud_spread, conformal_threshold, imagine_cloud, nearest_distance)
from data import collect
from models import make_model
from run_h2 import h2_one

# ---- Conformal threshold ---------------------------------------------------
def test_conformal_threshold_on_examples():
    scores = np.arange(1,20)  #n=19
    #alpha 0.05: k = ceil(20*0.95) = 19 -> 19th smallest score = 19
    assert conformal_threshold(scores, alpha=0.05)==19
    # alpha 0.10: k = ceil(20 * 0.90) = 18 -> 18
    assert conformal_threshold(scores, alpha=0.10) == 18
    # too few points for a 5% guarantee: k = ceil(11 * 0.95) = 11 > 10 -> never flag
    assert conformal_threshold(np.arange(10), alpha=0.05) == float("inf")


def test_conformal_false_alarm_rate_is_close_to_alpha():
    # The guarantee in action: calibrate on 500 random scores, then check how
    # often 50,000 fresh scores from the same distribution land above the threshold.
    rng = np.random.default_rng(0)
    rates = []
    for _ in range(20):                       # 20 independent calibrations
        q = conformal_threshold(rng.random(500), alpha=0.05)
        rates.append((rng.random(50_000) > q).mean())
    assert 0.035 < np.mean(rates) <= 0.055     # about 5%, never much above it


# ---- The scores ---------------------------------------------------------------
def _path(*cells):
    return np.array(cells)


def test_nearest_distance_and_spread():
    a = _path([1, 1], [2, 1], [3, 1])
    b = _path([1, 1], [1, 2], [1, 3])
    cloud = np.stack([a, b])
    assert nearest_distance(cloud, a) == 0.0        # reality matches one rollout
    assert cloud_spread(cloud) == 3.0                # (2 + 4) / 2 per step
    assert cloud_spread(np.stack([a, a, a])) == 0.0  # identical rollouts: no spread


def test_cloud_score_is_zero_when_reality_is_in_the_cloud():
    a = _path([1, 1], [2, 1])
    b = _path([1, 1], [1, 2])
    s = cloud_scores(np.stack([np.stack([a, b])]), np.stack([b]))
    assert s["cloud"][0] == 0.0 and s["nearest_of_n"][0] == 0.0


def test_confident_and_wrong_gets_a_large_score():
    # Spread 0 (the model is certain) but reality differs by 1 cell per step:
    # score = 1 / (0 + eps) = 4 with eps = 0.25.
    a = _path([1, 1], [2, 1])
    r = _path([1, 1], [1, 2])
    s = cloud_scores(np.stack([np.stack([a, a, a, a])]), np.stack([r]), eps=0.25)
    assert s["cloud"][0] == pytest.approx(2 / 0.25)   # Manhattan distance is 2 here


# ---- Clouds and splits ----------------------------------------------------------
@pytest.fixture(scope="module")
def data_p05():
    return collect(0.5, seed=0, n_starts=120)


def test_imagine_cloud_shape_and_reproducibility(data_p05):
    a = imagine_cloud(make_model("correct", 0.5), data_p05, n=4)
    b = imagine_cloud(make_model("correct", 0.5), data_p05, n=4)
    assert a.shape == (120, 4, data_p05["actions"].shape[1] + 1, 2)
    assert np.array_equal(a, b)
    # With randomness, the 4 rollouts of a window are not all identical.
    assert any(len({tuple(r.ravel()) for r in a[i]}) > 1 for i in range(120))


def test_calib_test_split_is_disjoint_and_complete():
    calib, test = calib_test_split(1000, seed=0)
    assert len(calib) == 500 and len(test) == 500
    assert set(calib).isdisjoint(test)
    assert sorted(set(calib) | set(test)) == list(range(1000))


# ---- The H2 measurements, on small datasets ---------------------------------------
def _get(rows, **match):
    return [r["value"] for r in rows if all(r[k] == v for k, v in match.items())]


def test_h2_without_randomness_is_perfect():
    rows = h2_one(0.0, 0, collect(0.0, seed=0, n_starts=150), n_oracle=10, n_cloud=4)
    assert _get(rows, gate="cloud", model="correct", measure="false_alarm_rate") == [0.0]
    assert _get(rows, gate="cloud", model="all_buggy", measure="catch_rate_clear") == [1.0]


def test_h2_cloud_beats_single_reference_with_randomness(data_p05):
    rows = h2_one(0.5, 0, data_p05, n_oracle=10, n_cloud=4)
    cloud = _get(rows, gate="cloud", model="all_buggy", measure="auroc_clear")[0]
    single = _get(rows, gate="single_ref", model="all_buggy", measure="auroc_clear")[0]
    assert cloud > single
