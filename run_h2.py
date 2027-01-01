"""
run_h2.py: H2, phase 1. Does the cloud gate fix what H1 found?

H2 (from the proposal): a distribution-aware gate keeps the random states,
catches planted model errors as reliably, and (later, phase 3) improves agents.

For every p and data seed, each gate gets a threshold from split conformal
prediction (target: 5% false alarms), set on half of the windows, and is then
judged on the other half:

  false_alarm_rate   correct model flagged on test windows   (should be <= ~5%)
  catch_rate         buggy model flagged where it is wrong
  catch_rate_clear   ... where it is CLEARLY wrong (bug matters in >= 20% of replays)
  auroc / auroc_clear   threshold-free separation of wrong vs correct
  share_kept, randomness_all, randomness_kept   practice shift

Gates compared (see cloud.py for the scores):
  single_ref_any    PROWL-style reference: 1 rollout, flag ANY divergence (no calibration)
  single_ref        1 rollout, conformal threshold
  uncertainty_only  spread of 4 rollouts, never looks at reality
  nearest_of_n      4 rollouts vs reality, not normalised
  cloud             4 rollouts vs reality, normalised by spread  <- H2
  oracle            true distribution (upper bound, needs a resettable simulator)

Run with:  python run_h2.py           (full, about 3-4 minutes)
           python run_h2.py --quick   (small, about 10 seconds)
Results:   results/h2.csv (long format, like sweep.csv)
"""

import argparse
import csv
import os
import time

import numpy as np
import config
from cloud import calib_test_split, cloud_scores, conformal_threshold, imagine_cloud
from env import GridWorld
from gate import path_tv, single_reference_scores, true_paths
from models import MODEL_NAMES, make_model
from run_sweep import (BUGGY, CLEAR_MIN, auroc, get_dataset, mean_over_seeds, model_paths, true_randomness, wrong_fraction, wrong_labels)

GATES = ("single_ref_any", "single_ref", "uncertainty_only", "nearest_of_n", "cloud", "oracle")

def h2_one(p, seed, data, n_oracle, n_cloud):
    """All H2 measurements for 1 dataset. Returns a list of row dicts."""
    rows=[]

    def add(gate, model, measure, value):
        rows.append(dict(p=p, seed=seed, gate=gate, model=model, measure=measure, value=float(value)))

    # --- Ground truth (same definitions as the H1 sweep) ----------------------
    truth = true_paths(GridWorld(p=p), data, n_seeds=n_oracle)
    randomness = true_randomness(truth)
    paths = {m: model_paths(make_model(m,p), data, n_oracle) for m in MODEL_NAMES}
    wrong = {m: wrong_labels(paths[m], paths["correct"]) for m in BUGGY}
    clear = {m: wrong_fraction(paths[m], paths["correct"]) >= CLEAR_MIN for m in BUGGY}

    # --- Every gate's score, for every model and window -----------------------
    scores = {g: {} for g in GATES}
    for m in MODEL_NAMES:
        model = make_model(m,p)
        single = single_reference_scores(model, data, metric="mean_step")
        scores["single_ref"][m] = single
        scores["single_ref_any"][m] = (single>0).astype(float) #1 = any divergence
        multi = cloud_scores(imagine_cloud(model, data, n=n_cloud), data["real_paths"])
        for g in ("uncertainty_only","nearest_of_n","cloud"):
            scores[g][m] = multi[g]
        scores["oracle"][m] = np.array([path_tv(pr, tr) for pr, tr in zip(paths[m], truth)])

    # --- Calibrate on one half, test on the other -----------------------------
    calib, test = calib_test_split(len(data["start_pos"]), seed)
    rand_test = randomness[test]

    for g in GATES:
        if g == "single_ref_any":
            q=0.5   #fixed: flags every divergence, like the H1 strict setting
        else:
            q = conformal_threshold(scores[g]["correct"][calib])
        s_test = {m: scores[g][m][test] for m in MODEL_NAMES}

        flagged_correct = s_test["correct"]>q
        add(g, "correct", "false_alarm_rate", flagged_correct.mean())

        pooled_wrong, pooled_clear, caught_wrong, caught_clear = [], [], [], []
        for m in BUGGY:
            w, c = wrong[m][test], clear[m][test]
            flagged = s_test[m]>q
            if w.any():
                add(g, m, "catch_rate", flagged[w].mean())
            if c.any():
                add(g,m, "catch_rate_clear", flagged[c].mean())
            add(g,m, "auroc_clear", auroc(s_test[m][c], s_test["correct"]))
            pooled_wrong.append(s_test[m][w])
            pooled_clear.append(s_test[m][c])
            caught_wrong.append(flagged[w])
            caught_clear.append(flagged[c])

        add(g, "all_buggy", "auroc", auroc(np.concatenate(pooled_wrong), s_test["correct"]))
        add(g, "all_buggy", "auroc_clear", auroc(np.concatenate(pooled_clear), s_test["correct"]))
        cw, cc = np.concatenate(caught_wrong), np.concatenate(caught_clear)
        add(g, "all_buggy", "catch_rate", cw.mean() if len(cw) else float("nan"))
        add(g, "all_buggy", "catch_rate_clear", cc.mean() if len(cc) else float("nan"))

        #practice hift, judged with corrcet model (as in H1)
        kept = ~flagged_correct
        add(g, "correct", "share_kept", kept.mean())
        add(g, "correct", "randomness_all", rand_test.mean())
        add(g, "correct", "randomness_kept", rand_test[kept].mean() if kept.any() else float("nan"))
    return rows

def main():
    parser = argparse.ArgumentParser(description="Run H2 phase 1 (cloud gate).")
    parser.add_argument("--quick", action="store_true", help="200 windows, 1 seed, 20 oracle replays (about 10 s)")
    args = parser.parse_args()
    n_starts = 200 if args.quick else config.N_STARTS
    seeds = config.DATA_SEEDS[:1] if args.quick else config.DATA_SEEDS
    n_oracle = 20 if args.quick else 50

    rows, start = [], time.time()
    for p in config.P_VALUES:
        for seed in seeds:
            rows += h2_one(p, seed, get_dataset(p, seed, n_starts), n_oracle, config.CLOUD_N)
            print(f"done p={p} seed={seed}  ({time.time() - start:.0f}s)")

    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    out = os.path.join(config.RESULTS_DIR, "h2_quick.csv" if args.quick else "h2.csv")
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved {len(rows)} rows to {os.path.relpath(out, config.PROJECT_DIR)}")
    print_summary(rows)


def print_summary(rows):
    def table(title, model, measure, fmt):
        print(f"\n{title}")
        print(f"{'p':>5} | " + " | ".join(f"{g:>16}" for g in GATES))
        for p in config.P_VALUES:
            vals = [mean_over_seeds(rows, p=p, gate=g, model=model, measure=measure) for g in GATES]
            print(f"{p:>5} | " + " | ".join(f"{v:>16{fmt}}" for v in vals))

    table("False-alarm rate on test windows (correct model; conformal target 5%)", "correct", "false_alarm_rate", ".0%")
    table("Catch rate on CLEARLY wrong windows (all buggy models)",
          "all_buggy", "catch_rate_clear", ".0%")
    table("AUROC on clearly wrong windows (all buggy models)",
          "all_buggy", "auroc_clear", ".2f")
    table("True randomness of KEPT states (compare with the 'all states' column below)",
          "correct", "randomness_kept", ".2f")
    print("\nTrue randomness of ALL test states: " + ", ".join(
        f"p={p}: {mean_over_seeds(rows, p=p, gate='cloud', model='correct', measure='randomness_all'):.2f}"
        for p in config.P_VALUES))
    print("\nCatch rate on clearly wrong windows, per model, cloud vs single_ref (conformal):")
    for m in BUGGY:
        vals = [(mean_over_seeds(rows, p=p, gate="single_ref", model=m, measure="catch_rate_clear"),
                 mean_over_seeds(rows, p=p, gate="cloud", model=m, measure="catch_rate_clear"))
                for p in config.P_VALUES]
        print(f"  {m:>14}: " + "  ".join(f"p={p}: {a:.0%} -> {b:.0%}"
                                          for p, (a, b) in zip(config.P_VALUES, vals)))


if __name__ =="__main__":
    main()
