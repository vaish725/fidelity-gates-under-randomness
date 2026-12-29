"""
gate.py: the fidelity gates.
 
1. Single-reference gate (PROWL-2-style). For each recorded window, imagine ONE
   rollout with the world model under the recorded actions, and measure how far
   it is from the ONE recorded real path. Large discrepancy -> flag the state.
   This is what PROWL-2's post describes: replay recorded actions through the
   world model and compare with "the recorded real trajectory".
 
2. Oracle gate (upper bound). For each window, compare the model's whole
   DISTRIBUTION of outcomes with the TRUE distribution from the oracle. This
   needs a resettable simulator, which real-world world models don't have, so it
   is not a practical gate. It shows how well a gate could do in principle.
 
PROWL-2's post does not name its discrepancy metric or how its threshold is
set. So this file offers a few reasonable metrics, and the sweep (next file)
tries EVERY threshold and reports AUROC, so no conclusion depends on a
threshold we picked ourselves.
"""

from collections import Counter

import numpy as np

import config
from data import start_state
from models import tv_distance
from oracle import oracle_rollouts, rollout

METRICS = ("mean_step", "final", "any")

# ---------------------------------------------------------------------------
# 1. Discrepancy between one imagined path and one real path
# ---------------------------------------------------------------------------
def discrepancy(imagined, real, metric="mean_step"):
    """
    How far apart two paths are. Both are arrays of shape (H+1, 2).

    First compute the Manhattan distance at each step: |row gap| + |col gap|,
    i.e. how many grid moves apart the two positions are. Then summarise:
      mean_step  average distance over steps 1..H   (default; uses the whole path)
      final      distance at the last step only      (cares only where you end up)
      any        1 if the paths differ anywhere, else 0  (the strictest possible gate)
    Step 0 is skipped: both paths start at the same recorded state by design.
    """
    # imagined - real has shape (H+1, 2); abs then sum over the last axis
    # (row, col) gives the Manhattan distance per step, shape (H+1,).
    per_step = np.abs(imagined-real).sum(axis=-1)
    if metric == "mean_step":
        return float(per_step[1:].mean())
    if metric == "final":
        return float(per_step[-1])
    if metric=="any":
        return float((per_step[1:]>0).any())
    raise ValueError(f"Unknown metric: {metric}")



# ---------------------------------------------------------------------------
# 2. The single-reference gate
# ---------------------------------------------------------------------------
def single_reference_scores(model, data, metric="mean_step",
                            seed_base=config.MODEL_SEED_BASE):
    """
    One discrepancy score per window: the model imagines one rollout, which is
    compared with the one real path. Returns an array of shape (N,).

    Window i uses seed seed_base + i, so every window gets its own imagined
    luck, and the whole run is reproducible.
    """
    n = len(data["start_pos"])
    scores = np.empty(n) #empty = allocate without filling: every slot is set below
    for i in range(n):
        imagined = rollout(model, start_state(data, i), data["actions"][i], seed_base+i)
        scores[i]=discrepancy(imagined, data["real_paths"][i], metric)

    return scores


def flag(scores, threshold):
    """The gate's decision: True = flagged (quarantined), False = kept."""
    return scores > threshold

# ---------------------------------------------------------------------------
# 3. The oracle gate (upper bound)
# ---------------------------------------------------------------------------
def _position_distribution(paths, t):
    """Distribution of positions at step t across many paths: {(r,c): prob}."""
    counts = Counter(tuple(int(x) for x in pos) for pos in paths[:,t])
    n = len(paths)
    return {pos: c / n for pos, c in counts.items()}

def path_tv(paths_a, paths_b):
    """
    How different two DISTRIBUTIONS of paths are: the TV distance between 
    position distributions at each step, averaged over steps 1..H.

    Why per step instead of comparing whole path: with randomness there are so 
    many possible whole paths that 50 samples rarely repeat one exactly, which 
    makes whole-path TV look large even for a correct model.
    Comparing positions step by step is far less noisy, and it matches the
    step-by-step view of the mean_step metric above.
    
    """
    steps = range(1, paths_a.shape[1])
    return float(np.mean([tv_distance(_position_distribution(paths_a, t), _position_distribution(paths_b,t)) for t in steps]))

def true_paths(real_env, data, n_seeds=50):
    """
    Oracle replays for every window. 
    Computed once per dataset, reused for every model, because the truth 
    desn't depend on which model is being judged.
    """
    return [oracle_rollouts(real_env, start_state(data,i), data["actions"][i],n_seeds=n_seeds, base_seed=config.ORACLE_SEED_BASE) for i in range(len(data["start_pos"]))]

def oracle_gate_scores(model, data, truth, n_seeds=50):
    """
    One score per window: how far the model's distribution is from the truth.
    0 = the model has the odds exactly right.

    All windows use the same model seeds(MODEL_SEED_BASE + 0..n_seeds-1), 
    so different mmodels face identical luck: any difference between models 
    comes from their rules, not from their random numbers.
    """
    scores = np.empty(len(truth))
    for i, true_i in enumerate(truth):
        pred_i = oracle_rollouts(model, start_state(data, i), data["actions"][i], n_seeds=n_seeds, base_seed=config.MODEL_SEED_BASE)
        scores[i] = path_tv(pred_i, true_i)
    return scores


# ---------------------------------------------------------------------------
# Running this file directly gives a first look at H1 (a preview, not the
# final result; the full sweep with all seeds and thresholds comes next).
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from data import collect
    from env import GridWorld
    from models import MODEL_NAMES, make_model

    N=300 #a smaller dataset so this preview runs in seconds
    print("Single-reference gate, 'any' metric (flags every divergence).")
    print("Share of windows flagged per model:\n")
    print(f"{'p':>5} | " + " | ".join(f"{m:>13}" for m in MODEL_NAMES))
    for p in config.P_VALUES:
        data = collect(p, seed=0, n_starts=N)
        rates =[]
        for name in MODEL_NAMES:
            scores = single_reference_scores(make_model(name,p), data, metric="any")
            rates.append(flag(scores,0.5).mean()) #score is 0 or 1, so 0.5 splits them
        print(f"{p:>5} | " + " | ".join(f"{r:>13.0%}" for r in rates))

    print("\nOracle gate at p = 0.3: average distance from the true distribution")
    data = collect(0.3, seed=0, n_starts=100)
    truth = true_paths(GridWorld(p=0.3), data)
    for name in MODEL_NAMES:
        s = oracle_gate_scores(make_model(name, 0.3), data, truth)
        print(f"  {name:14s} mean path TV = {s.mean():.3f}")