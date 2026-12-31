"""
run_sweep.py: run the whole H1 experiment and save the results.

For every randomness level p, every data seed, every world model and every discrepancy
metric, this measures:

    false-alarm rate    how often the CORRECT model is flagged      (H1, part 1)
    catch rate          how often a WRONG model is flagged where it is wrong
    AUROC               can ANY threshold separate wrong from correct?
                        (single-reference gate vs the oracle gate)
    practice shift      are the states the gate KEEPS less random than the full pool?       (H1, part 2)

Run with:   python run_sweep.py         (full run, about 2-3 minutes)
            python run_sweep.py --quick (small run, for checking things work)

Results go to results/sweep.csv in "long" format: 1 row per number, with
columns saying which p / seed / metric / threshold / model / measure it is.
Long format is easy to filter and plot, and adding a new measure later doesn't change the columns.
"""

import argparse
import csv
import os
import time

import numpy as np

import config
from data import collect, dataset_path, load_dataset, start_state
from env import GridWorld
from gate import METRICS, flag, path_tv, single_reference_scores, true_paths
from models import MODEL_NAMES, make_model
from oracle import end_distribution, oracle_rollouts

#Thresholds at which we report flag rates. 0 means "flag any divergence at all"
#For mean_step, 1 means "on average more than 1 cell part".
#AUROC covers every threshold, so these are only for readable example numbers.
THRESHOLDS = (0.0, 0.5, 1.0, 2.0)

BUGGY = tuple(m for m in MODEL_NAMES if m != "correct")

# Severity check: a window counts as "clearly wrong" if the bug changes the
# outcome in at least this share of the model's replays. Used to check that the
# low AUROC isn't just because many "wrong" windows are only barely wrong.
CLEAR_MIN=0.2


# ---------------------------------------------------------------------------
# 1. AUROC, written out so you can see exactly what it computes
# ---------------------------------------------------------------------------
def auroc(pos_scores, neg_scores):
    """
    Area under the ROC curve = the probability that a randomly chosen positive
    (a window where the model is wrong) gets a HIGHER score than a randomly
    chosen negative (a window judged with the correct model). Ties count half.

        1.0  the gate separates them perfectly at some threshold
        0.5  no better than a coin flip, at EVERY threshold
        <0.5 the gate prefers the wrong models

    Method (the Mann-Whitney rank formula): put all scores in one list, rank
    them from smallest (rank 1) to largest, giving tied scores their average
    rank. If positives tend to score higher, their ranks are high. Then
        AUROC = (sum of positive ranks - n_pos (n_pos + 1) / 2) / (n_pos * n_neg)
    This gives exactly the same answer as comparing every positive with every
    negative, but in one sort instead of n_pos x n_neg comparisons.
    """
    pos = np.asarray(pos_scores, dtype=float)
    neg = np.asarray(neg_scores, dtype=float)

    if len(pos)==0 or len(neg)==0:
        return float("nan")
    allscores = np.concatenate([pos,neg])
    #ordinal ranks 1...n in sorted order...
    order = allscores.argsort(kind="mergesort")
    ranks = np.empty(len(allscores))
    ranks[order]=np.arange(1,len(allscores)+1)
    #then replace each grp of tied scores by the group's average ranks.
    _, inverse, counts = np.unique(allscores, return_inverse=True, return_counts=True)
    rank_sums = np.bincount(inverse, weights=ranks)
    ranks = (rank_sums/counts)[inverse]
    n_pos, n_neg = len(pos), len(neg)
    return float((ranks[:n_pos].sum() - n_pos*(n_pos+1)/2)/(n_pos*n_neg))
                

# ---------------------------------------------------------------------------
# 2. Ground truth: where is each model ACTUALLY wrong?
# ---------------------------------------------------------------------------
def model_paths(model, data, n_seeds):
     """Each window's n_seeds model replays, all using the SAME seeds per window"""
     return [oracle_rollouts(model, start_state(data, i), data["actions"][i], n_seeds=n_seeds, base_seed=config.MODEL_SEED_BASE) for i in range(len(data["start_pos"]))]


def wrong_labels(buggy_paths, correct_paths):
    """
    True for each window where the buggy model behaves differently from the
    correct model.

    Why this is exact (no noise floor needed): every model replays with the
    same seeds, and the bugs never shift the random numbers (common random
    numbers, from env.py). So where a bug can't affect the outcome, the buggy
    replays are IDENTICAL to the correct ones, seed for seed. Any difference
    at all means the bug changed what happens: the model is wrong here.
    (Limit: a bug triggered only by a very rare slip could be missed by 50
    replays. Goes in the limitations list.)
    """
    return np.array([not np.array_equal(b,c) for b,c in zip(buggy_paths, correct_paths)])

def wrong_fraction(buggy_paths, correct_paths):
    """
    For each window: the share of replays (out of n_seeds) in which the bug
    changed the path. 0 = the bug never matters here; 1 = it matters every time.
    This measures HOW wrong a model is in a window, not just whether it is.

    (b != c) compares two (n_seeds, H+1, 2) arrays cell by cell;
    .any(axis=(1, 2)) asks "did this replay differ anywhere?", one answer per
    seed; .mean() turns those True/False answers into a share.
    """
    return np.array([(b!=c).any(axis=(1,2)).mean() for b,c in zip(buggy_paths, correct_paths)])

def true_randomness(truth):
    """
    How random each window's future really is: 1 - (probability of the most
    likely ending), from the oracle. 0 = fully predictable. 0.7 = even the best
    single guess is wrong 70% of the time. This is the ground-truth version of
    "how icy is this window", used for the practice-shift measure.
    """
    return np.array([1.0 - max(end_distribution(paths).values()) for paths in truth])


# ---------------------------------------------------------------------------
# 3. One dataset (one p, one seed): everything measured
# ---------------------------------------------------------------------------
def sweep_one(p, seed, data, n_oracle):
    """Returns a list of result rows (dicts) for 1 dataset"""
    rows =[]

    def add(metric, threshold, model, measure, value):
        rows.append(dict(p=p, seed=seed, metric=metric, threshold=threshold, model=model, measure=measure, value=value))

    #ground truth, computed once per dataset
    truth = true_paths(GridWorld(p=p), data, n_seeds=n_oracle)
    randomness = true_randomness(truth)
    paths = {m: model_paths(make_model(m,p), data, n_oracle) for m in MODEL_NAMES}
    wrong = {m: wrong_labels(paths[m], paths["correct"]) for m in BUGGY}
    frac = {m: wrong_fraction(paths[m], paths["correct"]) for m in BUGGY}
    clear = {m: frac[m]>=CLEAR_MIN for m in BUGGY} #clearly wrong windows only
    oracle_score = {m: np.array([path_tv(pr, tr) for pr, tr in zip(paths[m], truth)]) for m in MODEL_NAMES}

    for m in BUGGY:
        add("-", "-", m, "share_wrong", wrong[m].mean()) #how often the bug matters
        add("-","-",m,"share_clearly_wrong", clear[m].mean())
        
    #oracle gate AUROC (doesn't depend on single-reference metric)
    for m in BUGGY:
        add("oracle","-",m,"auroc", auroc(oracle_score[m][wrong[m]], oracle_score["correct"]))
    
    #pooled over all buggy models, so it can be compared directly with single-reference gate's polled AUROC below.
    add("oracle","-","all_buggy","auroc", auroc(np.concatenate([oracle_score[m][wrong[m]] for m in BUGGY]), oracle_score["correct"]))
    add("oracle","-","all_buggy","auroc_clear",auroc(np.concatenate([oracle_score[m][clear[m]] for m in BUGGY]), oracle_score["correct"]))

    
    for metric in METRICS:
        scores = {m: single_reference_scores(make_model(m,p), data, metric=metric) for m in MODEL_NAMES}

        #can ANY threshold separate wrong windows from correct ones?
        #Positives: windows where a buggy model is truly wrong.
        #NEgatives: all windows judged with the correct model.
        for m in BUGGY:
            add(metric, "-", m, "auroc", auroc(scores[m][wrong[m]], scores["correct"]))
        pooled = np.concatenate([scores[m][wrong[m]] for m in BUGGY])
        add(metric,"-","all_buggy","auroc",auroc(pooled, scores["correct"]))

        #Severity check: same AUROC, but positives are only the CLEARLY wrong windows. If this stays near 0.5, the problem isn't the "errors are tiny."
        for m in BUGGY:
            add(metric, "-",m, "auroc_clear",auroc(scores[m][clear[m]],scores["correct"]))
        pooled_clear = np.concatenate([scores[m][clear[m]] for m in BUGGY])
        add(metric,"-","all_buggy","auroc_clear",auroc(pooled_clear,scores["correct"]))

        for tau in THRESHOLDS:
            flagged_correct = flag(scores["correct"], tau)
            add(metric, tau, "correct","false_alarm_rate", flagged_correct.mean())
            for m in BUGGY:
                if wrong[m].any():
                    add(metric, tau, m, "catch_rate", flag(scores[m], tau)[wrong[m]].mean())

            #practice shift: compare the kept pool with the full pool
            kept = ~flagged_correct
            add(metric, tau, "correct", "share_kept", kept.mean())
            add(metric, tau, "correct", "randomness_all", randomness.mean())
            add(metric, tau, "correct", "randomness_kept", randomness[kept].mean() if kept.any() else float("nan"))
    return rows



# ---------------------------------------------------------------------------
# 4. The full sweep
# ---------------------------------------------------------------------------
def get_dataset(p, seed, n_starts):
    """Load dataset if it exists (and is right size), else collect it"""
    path = dataset_path(p, seed)
    if n_starts==config.N_STARTS and os.path.exists(path):
        return load_dataset(path)
    return collect(p, seed, n_starts=n_starts)


def main():
    #argparse reads options from cmd line eg: --quick
    parser = argparse.ArgumentParser(description="Run the H1 sweep.")
    parser.add_argument("--quick", action="store_true", help="200 windows, 1 seed, 20 oracle replays (about 10 s)")
    args = parser.parse_args()

    n_starts = 200 if args.quick else config.N_STARTS
    seeds = config.DATA_SEEDS[:1] if args.quick else config.DATA_SEEDS
    n_oracle = 20 if args.quick else 50

    rows, start = [], time.time()
    for p in config.P_VALUES:
        for seed in seeds:
            rows += sweep_one(p, seed, get_dataset(p, seed, n_starts), n_oracle)
            print(f"done p={p} seed={seed}  ({time.time() - start:.0f}s)")

    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    name="sweep_quick.csv" if args.quick else "sweep.csv"
    out = os.path.join(config.RESULTS_DIR, name)
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved {len(rows)} rows to {os.path.relpath(out, config.PROJECT_DIR)}")
    print_summary(rows)

def mean_over_seeds(rows, **match):
    """Average the 'value' of every row whole fields match the given ones."""
    vals = [r["value"] for r in rows if all(r[k]==v for k,v in match.items())]
    vals = [v for v in vals if not np.isnan(v)] #nan, skip it
    return float(np.mean(vals)) if vals else float("nan")

def print_summary(rows):
    """The headline numbers, averaged over seeds."""
    print("\nHeadline results (mean_step metric, averaged over seeds)")
    print(f"{'p':>5} | {'false alarms':>12} | {'AUROC single':>12} | {'AUROC oracle':>12}"f" | {'randomness all':>14} | {'randomness kept':>15}")
    for p in config.P_VALUES:
        fa = mean_over_seeds(rows, p=p, metric="mean_step", threshold=0.0, model="correct",measure="false_alarm_rate")
        au = mean_over_seeds(rows, p=p, metric="mean_step", model="all_buggy", measure="auroc")
        # oracle_vals=[mean_over_seeds(rows, p=p, metric="oracle",model=m, measure="auroc") for m in BUGGY]
        # oracle_vals=[v for v in oracle_vals if not np.isnan(v)]
        ao=mean_over_seeds(rows, p=p, metric="oracle",model="all_buggy", measure="auroc")
        ra= mean_over_seeds(rows, p=p, metric="mean_step", threshold=0.0,measure="randomness_all")
        rk= mean_over_seeds(rows, p=p, metric="mean_step", threshold=0.0,measure="randomness_kept")
        print(f"{p:>5} | {fa:>12.0%} | {au:>12.2f} | {ao:>12.2f} | {ra:>14.2f} | {rk:>15.2f}")
    
    print(f"\nSeverity check: AUROC using only CLEARLY wrong windows " f"(bug matters in >= {CLEAR_MIN:.0%} of replays), mean_step")
    print(f"{'p':>5} | {'single, all wrong':>17} | {'single, clear only':>18} | " f"{'oracle, clear only':>18}")
    for p in config.P_VALUES:
        a = mean_over_seeds(rows, p=p, metric="mean_step",model="all_buggy",measure="auroc")
        c=mean_over_seeds(rows, p=p, metric="mean_step",model="all_buggy",measure="auroc_clear")
        o=mean_over_seeds(rows,p=p, metric="oracle",model="all_buggy",measure="auroc_clear")
        print(f"{p:>5} | {a:>17.2f} | {c:>18.2f} | {o:>18.2f}")

    print("\nAUROC per model, single-reference gate (mean_step):")
    print(f"{'p':>5} | " + " | ".join(f"{m:>13}" for m in BUGGY))
    for p in config.P_VALUES:
        vals = [mean_over_seeds(rows, p=p, metric="mean_step", model=m, measure="auroc") for m in BUGGY]
        print(f"{p:>5} | " + " | ".join(f"{v:>13.2f}" for v in vals))

if __name__=="__main__":
    main()