"""
cloud.py: H2, the "cloud" gate, plus the baselines it is compared against.
 
The single-reference gate asks: "is the ONE imagined rollout close to the ONE
real path?" With randomness, a correct model fails that test constantly.
 
The cloud gate asks a fairer question: "is the real path something the model
COULD plausibly have produced?" It does that in three steps (the proposal's
method):
  1. Imagine N rollouts from the same start with the same actions: a "cloud"
     of what the model thinks could happen.
  2. Surprise score = (distance from the real path to the NEAREST rollout)
                      / (how spread out the cloud is).
     Dividing by the spread makes the gate strict where the model predicts
     one outcome and relaxed where it predicts many.
  3. Flag a state only if its score is above a threshold set by split
     conformal prediction, which caps the false-alarm rate at ALPHA (5%).
 
To see which ingredient does the work, four scores are compared:
  single_ref        1 rollout vs real                  (PROWL-2-style, from gate.py)
  uncertainty_only  spread of N rollouts, ignores real (an uncertainty filter)
  nearest_of_n      N rollouts vs real, no division    (multi-sample, unnormalised)
  cloud             N rollouts vs real, divided by spread (the full H2 gate)
"""
import numpy as np
import config
from data import start_state
from gate import discrepancy
from oracle import rollout


# ---------------------------------------------------------------------------
# 1. Imagining a cloud of rollouts
# ---------------------------------------------------------------------------
def imagine_cloud(model, data, n=config.CLOUD_N, seed_base=config.CLOUD_SEED_BASE):
    """
    For every window, n imagined rollouts from the model.
    Returns an array of shape (N_windows, n, H+1, 2).

    Window i, rollout k uses seed seed_base + i * n + k:
        - every rollout of every window gets its own luck;
        - the seeds depend only on (i, k), so every MODEL sees the same luck in
        the same slot (common random numbers again), and any difference
        between models comes from their rules;
        - starting at 100,000 keeps these seeds apart from the oracle's
        (10,000+) and from the replays used for ground-truth labels (1,000+).
        If the gate reused those, it would be partly grading itself with the
        answer key.
    """
    n_windows = len(data["start_pos"])
    clouds=np.empty((n_windows, n, data["actions"].shape[1]+1,2),dtype=np.int64)
    for i in range(n_windows):
        s,acts=start_state(data,i),data["actions"][i]
        for k in range(n):
            clouds[i,k]=rollout(model,s,acts,seed_base+i*n+k)
    return clouds



# ---------------------------------------------------------------------------
# 2. The scores
# ---------------------------------------------------------------------------
def cloud_spread(cloud):
    """
    How spread out 1 cloud is: the average distance between every pair of its
    rollouts (mean_step metric, ie. average grid distance per step).
    0 means all rollouts are identical (the model predicts 1 certain outcome).
    """
    n = len(cloud)
    dists=[discrepancy(cloud[a],cloud[b]) for a in range(n) for b in range(a+1,n)]
    return float(np.mean(dists))

def nearest_distance(cloud, real):
    """Distance from the real path to the closest rollout in the cloud"""
    return min(discrepancy(c,real) for c in cloud)

def cloud_scores(clouds, real_paths, eps=config.CLOUD_EPS):
    """
    Returns a dict of score arrays, one score per window, for the three
    multi-sample scores. Higher = more suspicious, for all of them.

    Why "nearest" and not "average distance to the cloud": if reality matches
    ANY plausible outcome the model imagined, the model was right. Averaging
    would punish a correct model just for imagining other valid outcomes,
    which is the very mistake the single-reference gate makes.

    Why divide by spread + eps: a model that says "exactly this will happen"
    (spread 0) and is wrong gets a huge score, which is right, because it was
    confidently wrong. A model that says "many things could happen" gets more
    slack. eps (a quarter of a cell) only stops division by zero; it barely
    matters once the cloud has any spread.
    """
    spread = np.array([cloud_spread(c) for c in clouds])
    near = np.array([nearest_distance(c,r) for c,r in zip(clouds, real_paths)])
    return {
        "uncertainty_only": spread,     #ignores reality completely
        "nearest_of_n": near,           #uses reality, not normalized
        "cloud": near / (spread+eps),   #full H2 score
    }


# ---------------------------------------------------------------------------
# 3. Split conformal prediction: a threshold with a false-alarm guarantee
# ---------------------------------------------------------------------------
def conformal_threshold(calib_scores, alpha=config.ALPHA):
    """
    Pick a threshold so that a NEW state judged with a correct model is
    flagged with probability at most alpha.

    Method: take the scores of n calibration states known to be correct, sort
    them, and use the k-th smallest, where k = ceil((n + 1)(1 - alpha)).
    Flag a new state only if its score is strictly above that value.

    Why it works: if the new state is exchangeable with the calibration states
    (drawn the same way), its score is equally likely to land in any of the
    n + 1 positions among them. It lands above the k-th one in at most
    n + 1 - k of those positions, which is at most alpha (n + 1). The "+ 1"
    is what turns "roughly 5%" into a guarantee. If k > n there aren't enough
    calibration states for that guarantee, so nothing is flagged.

    This works for ANY score, including the single-reference one. So the H2
    comparison is not "which gate has fewer false alarms" (conformal fixes
    both at 5%), but "at the same 5% false alarms, which gate catches more
    wrong models and keeps more of the random states?"
    """
    scores = np.sort(np.asarray(calib_scores, dtype=float))
    n=len(scores)
    k = int(np.ceil((n+1)*(1-alpha)))
    if k>n:
        return float("inf")
    return float(scores[k-1])


def calib_test_split(n_windows, seed, calib_share=config.CALIB_SHARE):
    """
    Randomly split window indices into calibration and test sets.
    Random (not 1st half / 2nd half) so both halves are drawn the same way, which
    is exactly the exchangeability conformal prediction needs.
    """
    rng = np.random.default_rng(seed + config.SPLIT_SEED_OFFSET)
    order = rng.permutation(n_windows)
    n_calib = int(n_windows*calib_share)
    return np.sort(order[:n_calib]), np.sort(order[n_calib:])