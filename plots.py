"""
plots.py: figures for the write-up

Run with: python plots.py   (saves PNGs into results/figures/, about 20 s)

3 figures , each with 1 job:
    fig1_world.png              the setup: the map, and where the recorded start states are
    fig2_outcome_spread.png     the core idea: as p grows, 1 start + 1 action sequence spreads 
                                over many possible endings
    fig3_flag_rates.png         the 1st result: how often the single-reference gate
                                flags each model, as p grows (3 seeds, with error bars)
    fig4_auroc.png              can ANY threshold separate wrong models from cirrect ones?
                                single-reference vs oracle gate, plus per-model detail
    fig5_practice_shift.png     are the state sthe agte keeps less random than the rest?
    fig6_h2_cloud_gate.png   H2: at the same 5% false alarms, which gate catches more?
 

Figures 4 and 5 read results/sweep.csv, so run `python run_sweep.py` first.
figure 6 reads results/h2.csv (run `python run_h2.py` first).

"""
import csv
import os

import matplotlib

matplotlib.use("Agg") #draw to files only, no window (works on any machine)
import matplotlib.pyplot as plt #noqa: E402 (must come after matplotlib.use)
import numpy as np

import config 
from data import collect, dataset_path, load_dataset
from env import DOWN, ICE, RIGHT, WALL, EnvState, GridWorld
from gate import flag, single_reference_scores
from models import MODEL_NAMES, make_model
from oracle import end_distribution, oracle_rollouts

FIG_DIR = os.path.join(config.RESULTS_DIR, "figures")

# ---------------------------------------------------------------------------
# Colours and style, chosen once and used everywhere
# ---------------------------------------------------------------------------
# Text and chart chrome: dark ink for main text, grey for secondary text,
# very light gridlines so the data stands out, not the scaffolding.
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

#1 color per model, in a FIXED order 
#Fixed order means "correct" is always blue in every figure, so readers learn the color once
MODEL_COLORS = {
    "correct": "#257de0",        # blue
    "missing_wall": "#f47230",   # orange
    "teleport": "#00b894",       # aqua
    "overconfident": "#f2a600",  # yellow
}

#different marker shapes too, so the lines can be told apart without color
MODEL_MARKERS = {"correct":"o","missing_wall":"s","teleport":"^","overconfident":"D"}

#sequnetial color scale (light = little, dark = a lot) for heatmaps: 1 hue only
BLUES = matplotlib.colors.LinearSegmentedColormap.from_list(
    "blues",["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])

plt.rcParams.update({
    "font.size":10, "text.color":INK, "axes.labelcolor": INK_2
,
"axes.edgecolor": AXIS, "xtick.color":INK_2, "ytick.color": INK_2,
"axes.spines.top": False, "axes.spines.right": False,
"figure.dpi": 150, "savefig.bbox": "tight", "figure.facecolor":"white",
})

def get_dataset(p,seed):
    """Load a saved dataser, or collect it if datasers/ hasn't been generated yet"""
    path = dataset_path(p,seed)
    return load_dataset(path) if os.path.exists(path) else collect(p,seed)

def draw_map(ax, env, values=None, cmap=None, vmax=None):
    """
    draw the grid on a matplotlib axis.
    Walls are dark grey, If 'values' (a grid of numbers) is given, the free cells
    are colored by it. otherwise ice is light blue and floor is white.
    """
    h, w = env.grid.shape
    for r in range(h):
        for c in range(w):
            if env.grid[r,c]==WALL:
                color = "#4a4a4a"
            elif values is not None:
                color = cmap(values[r,c]/vmax)
            else:
                color = "#cce3fd" if env.grid[r,c]==ICE else "white"
            #each cell is a 1x1 square; the white edge acts as a 2px gap between cells.
            ax.add_patch(plt.Rectangle((c,r),1,1,facecolor=color, edgecolor="white",linewidth=1.5))
    ax.set_xlim(0,w)
    ax.set_ylim(h,0) #flip so row 0 is at the top, like the text map
    ax.set_aspect("equal")
    ax.axis("off")

# ---------------------------------------------------------------------------
# Figure 1: the world and the data
# ---------------------------------------------------------------------------
def fig_world():
    env = GridWorld()
    data = get_dataset(0.3,0)
    counts = np.zeros(env.grid.shape)
    np.add.at(counts, (data["start_pos"][:,0], data["start_pos"][:,-1]),1)

    fig, (a,b) = plt.subplots(1,2,figsize=(8.4,4.2))

    draw_map(a, env)

    for (r,c), label in ((env.start_pos, "S"), (env.goal_pos,"G")):
        a.text(c+0.5, r+0.5, label, ha="center", va="center", fontsize=13, fontweight="bold", color=INK)
    a.text(4.5, 4.5, "ice", ha="center", va="center", color="#1b64be", fontsize=10)
    a.set_title("The gridworld\nslips happen only on ice (light blue)", fontsize=10, color=INK, loc="left")

    draw_map(b, env, values=counts, cmap=BLUES, vmax=counts.max())
    for r in range(env.grid.shape[0]):
        for c in range(env.grid.shape[1]):
            if env.grid[r,c] != WALL and counts[r,c]>0:
                #dark cells get white numbers, light cells get dark numbers
                txt = "white" if counts[r,c]>0.5*counts.max() else INK
                b.text(c+0.5, r+0.5, int(counts[r,c]), ha="center", va="center", fontsize=7.5, color=txt)
    b.set_title("Where the 1,000 recorded start states are\n(p = 0.3, seed 0)", fontsize=10, color=INK, loc="left")

    save(fig, "fig1_world.png")

# ---------------------------------------------------------------------------
# Figure 2: one start, one action sequence, four levels of randomness
# ---------------------------------------------------------------------------
def fig_outcome_spread():
    start = EnvState(pos=(2,3), t=0, done=False)
    actions = [DOWN, RIGHT, RIGHT, RIGHT, DOWN, DOWN]
    n = 2000 #many replays, so the probabilities are precise
    env = GridWorld()

    fig, axes = plt.subplots(1,4,figsize=(12,3.5))
    for ax, p in zip(axes, config.P_VALUES):
        dist = end_distribution(oracle_rollouts(GridWorld(p=p), start, actions, n_seeds=n))
        probs = np.zeros(env.grid.shape)
        for [r,c], prob in dist.items():
            probs[r,c]=prob
        #same color scale (0 to 1) in every panel, so panels are comparable.
        #A square-root scale(gamma 0.5) makes small probabilities visible
        #instead of fading into white; the printed numbers carry exact values.
        draw_map(ax, env, values=np.sqrt(probs), cmap=BLUES, vmax=1.0)
        for [r,c] , prob in dist.items():
            if prob >= 0.03:
                #label cells with at least 3%, to avoid clutter
                txt="white" if prob>0.3 else INK
                ax.text(c+0.5, r+0.5, f"{prob * 100:.0f}", ha="center",va="center",fontsize=7.5, color=txt)
        #mark the start cell with an outline
        ax.add_patch(plt.Rectangle((start.pos[1], start.pos[0]),1,1,fill=False,edgecolor=INK, linewidth=1.5))

        top = max(dist.values())
        endings = "1 possible ending" if len(dist)==1 else f"{len(dist)} possible endings"
        ax.set_title(f"p = {p}\n{endings}\nmost likely: {top:.0%}", fontsize=9.5, color=INK, loc="left")

    fig.suptitle("Same start (outlined), same 6 actions: where you end up, "
        "2,000 replays per panel",
        x=0.02, ha="left",fontsize=11, color=INK, y=1.08)
    fig.text(0.02, 0.0, "Cell shade = probability of ending there "
             "(square-root scale). Numbers are percentages, shown for cells with 3% or more.",
             fontsize=8.5, color=INK_2)
    save(fig, "fig2_outcome_spread.png")


# ---------------------------------------------------------------------------
# Figure 3: how often the single-reference gate flags each model
# ---------------------------------------------------------------------------
def fig_flag_rates():
    #rates[model] is a (number of p values) x (number of seeds) table
    rates = {m: np.zeros((len(config.P_VALUES), len(config.DATA_SEEDS))) for m in MODEL_NAMES}
    for i, p in enumerate(config.P_VALUES):
        for j, seed in enumerate(config.DATA_SEEDS):
            data = get_dataset(p, seed)
            for m in MODEL_NAMES:
                scores = single_reference_scores(make_model(m,p),data, metric="any")
                rates[m][i,j]=flag(scores, 0.5).mean()
    fig, ax = plt.subplots(figsize=(7.2,4.4))
    x = np.array(config.P_VALUES)
    for m in MODEL_NAMES:
        mean = rates[m].mean(axis=1)*100 #average over seeds, in %
        sd = rates[m].std(axis=1, ddof=1)*100 #spread across seeds
        ax.errorbar(x, mean, yerr=sd, color=MODEL_COLORS[m], marker=MODEL_MARKERS[m], markersize=7, linewidth=2, capsize=3, label=m.replace("_"," "))
    
    ax.set_xticks(x)
    ax.set_xlim(-0.03, 0.53)
    ax.set_ylim(0, 100)
    ax.set_xlabel("randomness p (chance of slipping on ice)")
    ax.set_ylabel("windows flagged by the gate (%)")
    ax.yaxis.grid(True, color=GRID, linewidth=0.0)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    ax.set_title("A perfectly correct model gets flagged more and more as randomness grows", fontsize=11, color=INK, loc="left", pad=22)
    ax.text(0,1.02, "Single-reference gate, strictest setting (flag any divergence). "
            "Mean of 3 seeds x 1,000 windows; bars = ±1 SD across seeds.",
            transform=ax.transAxes, fontsize=8.5, color=INK_2)
    save(fig, "fig3_flag_rates.png")



# ---------------------------------------------------------------------------
# Reading the sweep results (figures 4 and 5)
# ---------------------------------------------------------------------------
SWEEP_CSV = os.path.join(config.RESULTS_DIR, "sweep.csv")
H2_CSV = os.path.join(config.RESULTS_DIR, "h2.csv")


def load_sweep(path=SWEEP_CSV):
    """Read a results CSV into a list of dicts, with 'value' as a number."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["value"] = float(r["value"])   # "nan" becomes float('nan')
    return rows


def seed_stats(rows, **match):
    """
    For each p: mean and SD across seeds of the rows matching the given fields.
    CSV values are text, so p is matched as text too ("0.1"), then converted.
    Returns two arrays (means, sds), one entry per p in config.P_VALUES.
    """
    means, sds = [], []
    for p in config.P_VALUES:
        vals = [r["value"] for r in rows
                if r["p"] == str(p) and all(r[k] == str(v) for k, v in match.items())]
        vals = np.array([v for v in vals if not np.isnan(v)])
        means.append(vals.mean() if len(vals) else np.nan)
        sds.append(vals.std(ddof=1) if len(vals) > 1 else 0.0)
    return np.array(means), np.array(sds)


def style_axis(ax, ylabel, ylim):
    ax.set_xticks(config.P_VALUES)
    ax.set_xlim(-0.03, 0.53)
    ax.set_ylim(*ylim)
    ax.set_xlabel("randomness p (chance of slipping on ice)")
    ax.set_ylabel(ylabel)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------------------
# Figure 4: AUROC, single-reference gate vs oracle gate
# ---------------------------------------------------------------------------
# Gates get their own colours, different from the model colours, so that no
# colour means two different things anywhere in the write-up.
GATE_COLORS = {"single": "#6a4ce2", "oracle": "#191919"}   # violet, dark grey


def fig_auroc(rows):
    x = np.array(config.P_VALUES)
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 4.4), sharey=True)

    # Left: pooled over all buggy models. Solid = all wrong windows,
    # dashed = clearly wrong windows only (the severity check).
    lines = [
        ("single", "auroc", "-", "o", "single-reference gate, all wrong windows"),
        ("single", "auroc_clear", "--", "o", "single-reference gate, clearly wrong only"),
        ("oracle", "auroc", "-", "s", "oracle gate, all wrong windows"),
        ("oracle", "auroc_clear", "--", "s", "oracle gate, clearly wrong only"),
    ]
    for gate, measure, ls, mk, label in lines:
        metric = "mean_step" if gate == "single" else "oracle"
        mean, sd = seed_stats(rows, metric=metric, model="all_buggy", measure=measure)
        a.errorbar(x, mean, yerr=sd, color=GATE_COLORS[gate], linestyle=ls, marker=mk,
                   markersize=7, linewidth=2, capsize=3, label=label)
    a.axhline(0.5, color=INK_2, linewidth=1, linestyle=":")
    a.text(0.52, 0.515, "coin flip", ha="right", va="bottom", fontsize=8.5, color=INK_2)
    style_axis(a, "AUROC (1 = perfect, 0.5 = coin flip)", (0.35, 1.03))
    a.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2,
             fontsize=8.5)
    a.set_title("All buggy models together", fontsize=10, color=INK, loc="left")

    # Right: single-reference gate, per model, clearly wrong windows only.
    for m in ("missing_wall", "teleport", "overconfident"):
        mean, sd = seed_stats(rows, metric="mean_step", model=m, measure="auroc_clear")
        b.errorbar(x, mean, yerr=sd, color=MODEL_COLORS[m], marker=MODEL_MARKERS[m],
                   markersize=7, linewidth=2, capsize=3, label=m.replace("_", " "))
    b.axhline(0.5, color=INK_2, linewidth=1, linestyle=":")
    style_axis(b, "", (0.35, 1.03))
    b.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3,
             fontsize=8.5)
    b.set_title("Single-reference gate, per model (clearly wrong windows)",
                fontsize=10, color=INK, loc="left")

    fig.suptitle("With randomness, the single-reference gate loses most of its ability "
                 "to tell wrong models from correct ones", x=0.01, ha="left",
                 fontsize=11.5, color=INK, y=1.07)
    fig.text(0.01, 0.97, "Mean of 3 seeds × 1,000 windows; bars = ±1 SD across seeds. "
             "Clearly wrong = the bug changes the outcome in at least 20% of replays.\n"
             "The overconfident model is correct at p = 0, so it has no point there.",
             fontsize=8.5, color=INK_2)
    save(fig, "fig4_auroc.png")


# ---------------------------------------------------------------------------
# Figure 5: practice shift
# ---------------------------------------------------------------------------
def fig_practice_shift(rows):
    x = np.array(config.P_VALUES)
    fig, ax = plt.subplots(figsize=(7.2, 4.4))

    series = [
        ("randomness_all", "0.0", "#191919", "-", "o", "all recorded states"),
        ("randomness_kept", "0.0", "#257de0", "-", "o",
         "states kept by the gate (strictest: any divergence)"),
        ("randomness_kept", "1.0", "#257de0", "--", "o",
         "states kept by the gate (lenient: > 1 cell apart on average)"),
    ]
    for measure, tau, color, ls, mk, label in series:
        mean, sd = seed_stats(rows, metric="mean_step", threshold=tau, measure=measure)
        ax.errorbar(x, mean, yerr=sd, color=color, linestyle=ls, marker=mk,
                    markersize=7, linewidth=2, capsize=3, label=label)

    # Note how much of the pool survives at the strictest setting.
    kept, _ = seed_stats(rows, metric="mean_step", threshold="0.0", measure="share_kept")
    ax.annotate(f"only {kept[-1]:.0%} of states kept", (x[-1], 0.20), xytext=(-8, -22),
                textcoords="offset points", ha="right", fontsize=8.5, color=INK_2)

    style_axis(ax, "true randomness of a state\n(1 − chance of its most likely outcome)",
               (0, 0.75))
    ax.legend(frameon=False, loc="upper left", fontsize=8.5)
    ax.set_title("The gate keeps the predictable states and throws out the random ones",
                 fontsize=11, color=INK, loc="left", pad=22)
    ax.text(0, 1.02, "Correct model, mean_step metric. Mean of 3 seeds × 1,000 windows; "
            "bars = ±1 SD across seeds.", transform=ax.transAxes, fontsize=8.5, color=INK_2)
    save(fig, "fig5_practice_shift.png")


# ---------------------------------------------------------------------------
# Figure 6: H2, the cloud gate
# ---------------------------------------------------------------------------
# Colours for the H2 gates: three colourblind-checked hues for the practical
# gates, and greys for the two reference lines (oracle, uncertainty-only).
H2_GATES = [
    # (gate, label, colour, line style, marker)
    ("single_ref", "single-reference (PROWL-2-style), calibrated", "#6a4ce2", "-", "o"),
    ("nearest_of_n", "4 rollouts, nearest distance (not normalised)", "#008a17", "-", "^"),
    ("cloud", "cloud gate: 4 rollouts, normalised by spread (H2)", "#e24d8b", "-", "s"),
    ("uncertainty_only", "uncertainty only (ignores reality)", "#9c9c9c", ":", "v"),
    ("oracle", "oracle: true distribution (upper bound)", "#191919", "--", "D"),
]


def fig_h2(rows):
    x = np.array(config.P_VALUES)
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.6),
                               gridspec_kw={"width_ratios": [1.25, 1]})

    # Left: catch rate on clearly wrong windows, every gate at ~5% false alarms.
    for gate, label, color, ls, mk in H2_GATES:
        mean, sd = seed_stats(rows, gate=gate, model="all_buggy", measure="catch_rate_clear")
        a.errorbar(x, mean * 100, yerr=sd * 100, color=color, linestyle=ls, marker=mk,
                   markersize=7, linewidth=2, capsize=3, label=label)
    style_axis(a, "clearly wrong windows caught (%)", (0, 105))
    a.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1,
             fontsize=8.5)
    a.set_title("All buggy models together", fontsize=10, color=INK, loc="left")

    # Right: per model, at p = 0.5, grouped bars.
    models = ("missing_wall", "teleport", "overconfident")
    gates = [g for g in H2_GATES if g[0] in ("single_ref", "cloud", "oracle")]
    width = 0.26
    for j, (gate, label, color, _, _) in enumerate(gates):
        means, sds = [], []
        for m in models:
            vals = [r["value"] for r in rows if r["p"] == "0.5" and r["gate"] == gate
                    and r["model"] == m and r["measure"] == "catch_rate_clear"]
            means.append(np.mean(vals) * 100)
            sds.append(np.std(vals, ddof=1) * 100)
        pos = np.arange(len(models)) + (j - 1) * width
        b.bar(pos, means, width=width - 0.03, color=color, yerr=sds, capsize=3,
              error_kw={"elinewidth": 1, "ecolor": INK_2}, label=label.split(":")[0].split(" (")[0])
        for xp, v, e in zip(pos, means, sds):
            # Label above the error bar, not on it.
            b.text(xp, v + e + 2, f"{v:.0f}", ha="center", va="bottom", fontsize=8, color=INK)
    b.set_xticks(np.arange(len(models)))
    b.set_xticklabels([m.replace("_", " ") for m in models])
    b.set_ylim(0, 105)
    b.set_ylabel("clearly wrong windows caught (%)")
    b.yaxis.grid(True, color=GRID, linewidth=0.8)
    b.set_axisbelow(True)
    b.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3,
             fontsize=8.5)
    b.set_title("Per model, at p = 0.5", fontsize=10, color=INK, loc="left")

    fig.suptitle("At the same 5% false-alarm rate, the cloud gate catches more errors, "
                 "but the gain is almost entirely the calibration error", x=0.01, ha="left",
                 fontsize=11.5, color=INK, y=1.07)
    fig.text(0.01, 0.97, "Every gate's threshold is set by split conformal prediction "
             "(target 5% false alarms on the correct model; measured 4-6%). "
             "Mean of 3 seeds; bars = ±1 SD across seeds.\n"
             "Clearly wrong = the bug changes the outcome in at least 20% of replays.",
             fontsize=8.5, color=INK_2)
    save(fig, "fig6_h2_cloud_gate.png")


def save(fig, name):
    os.makedirs(FIG_DIR, exist_ok=True)
    path = os.path.join(FIG_DIR, name)
    fig.savefig(path)
    plt.close(fig)
    print("saved", os.path.relpath(path, config.PROJECT_DIR))


if __name__ == "__main__":
    fig_world()
    fig_outcome_spread()
    fig_flag_rates()
    if os.path.exists(SWEEP_CSV):
        rows = load_sweep()
        fig_auroc(rows)
        fig_practice_shift(rows)
    else:
        print("Skipping figures 4 and 5: run `python run_sweep.py` first.")
    if os.path.exists(H2_CSV):
        fig_h2(load_sweep(H2_CSV))
    else:
        print("Skipping figure 6: run `python run_h2.py` first.")
