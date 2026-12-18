"""
Step 6: does interoceptive noise change eating behavior?

2 x 4 factorial, multiple seeds per cell:

    reward regime  : ASYMMETRIC (spec)  vs  SYMMETRIC (control)
    accuracy       : 0.95, 0.80, 0.60, 0.45

The control arm exists to answer the confound. In the spec's reward table
undershooting (-2 Starving) costs twice what overshooting (-1 Very Full) does,
so a rational agent overeats on purpose regardless of signal quality. The
symmetric table removes that directional incentive. Any noise effect that
survives symmetrization is attributable to signal reliability; any effect that
disappears was loss asymmetry all along.
"""

import csv
import json

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from hunger_pomdp import RewardModel, LEVELS, N
from simulate import run_episode, summarize, BURN_IN

ACCURACIES = [0.95, 0.80, 0.60, 0.45]
REGIMES = {
    "asymmetric": RewardModel.ASYMMETRIC,          # original spec (target shift + asymmetry)
    "symmetric": RewardModel.SYMMETRIC,
    "matched_asymmetric": RewardModel.MATCHED_ASYMMETRIC,  # same target, fullness half cost
}
N_SEEDS = 30
STEPS = 100
NUM_SIMS = 400

METRICS = ["eat_rate", "gap_sd", "mean_gap", "mean_trigger",
           "pct_very_full", "pct_starving", "pct_comfortable",
           "mean_reward", "mean_entropy"]


def run_sweep(path="sweep_results.csv", only_regime=None, append=False,
              num_sims=NUM_SIMS):
    rows = []
    regimes = ({only_regime: REGIMES[only_regime]} if only_regime else REGIMES)
    total = len(regimes) * len(ACCURACIES) * N_SEEDS
    done = 0

    for regime, table in regimes.items():
        for acc in ACCURACIES:
            for seed in range(N_SEEDS):
                log = run_episode(accuracy=acc, steps=STEPS, seed=seed,
                                  num_sims=num_sims, discomfort=table)
                s = summarize(log, f"{regime}/{acc}")
                row = {"regime": regime, "accuracy": acc, "seed": seed}
                row.update({m: float(s[m]) for m in METRICS})
                row["trigger_dist"] = json.dumps(s["trigger_dist"])
                rows.append(row)
                done += 1
                print(f"[{done:>3}/{total}] {regime:<10} acc={acc:.2f} "
                      f"seed={seed}  eat_rate={s['eat_rate']:.3f}",
                      flush=True)

    import os
    mode = "a" if (append and os.path.exists(path)) else "w"
    with open(path, mode, newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        if mode == "w":
            w.writeheader()
        w.writerows(rows)
    return rows


def load_rows(path="sweep_results.csv"):
    out = []
    with open(path) as f:
        for r in csv.DictReader(f):
            r["accuracy"] = float(r["accuracy"])
            r["seed"] = int(r["seed"])
            for m in METRICS:
                r[m] = float(r[m])
            out.append(r)
    return out


def aggregate(rows):
    """mean and standard error per (regime, accuracy) cell."""
    agg = {}
    for regime in [r for r in REGIMES if any(x["regime"] == r for x in rows)]:
        for acc in ACCURACIES:
            cell = [r for r in rows
                    if r["regime"] == regime and r["accuracy"] == acc]
            agg[(regime, acc)] = {
                m: (float(np.mean([c[m] for c in cell])),
                    float(np.std([c[m] for c in cell], ddof=1) / np.sqrt(len(cell))))
                for m in METRICS
            }
    return agg


def plot_sweep(agg, path="noise_sweep.png"):
    panels = [
        ("eat_rate", "Eating frequency", "fraction of steps"),
        ("gap_sd", "Erraticness of meal timing", "SD of inter-meal gap"),
        ("mean_trigger", "Satiety level when eating", "0=Starving .. 4=Very Full"),
        ("pct_very_full", "Time spent Very Full", "fraction of steps"),
        ("pct_starving", "Time spent Starving", "fraction of steps"),
        ("mean_reward", "Regulation quality", "mean reward/step"),
    ]
    colors = {"asymmetric": "tab:red", "symmetric": "tab:blue",
              "matched_asymmetric": "tab:orange"}
    markers = {"asymmetric": "o", "symmetric": "s", "matched_asymmetric": "^"}

    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5))
    x = np.array(ACCURACIES)

    for ax, (metric, title, ylab) in zip(axes.ravel(), panels):
        for regime in sorted({k[0] for k in agg}):
            mu = np.array([agg[(regime, a)][metric][0] for a in ACCURACIES])
            se = np.array([agg[(regime, a)][metric][1] for a in ACCURACIES])
            ax.errorbar(x, mu, yerr=se, marker=markers[regime], capsize=3,
                        lw=1.8, color=colors[regime],
                        label=f"{regime} reward")
            ax.fill_between(x, mu - se, mu + se, color=colors[regime], alpha=0.12)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("interoceptive accuracy")
        ax.set_ylabel(ylab, fontsize=8)
        ax.invert_xaxis()          # left = reliable signal, right = noisy
        ax.grid(alpha=0.25)

    axes[0][0].legend(fontsize=8)
    fig.suptitle(
        "Step 6: effect of interoceptive noise, with symmetric-reward control "
        f"({N_SEEDS} seeds/cell, {STEPS} steps, burn-in {BURN_IN} excluded)",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def print_table(agg):
    hdr = f"{'regime':<11}{'acc':>6}" + "".join(f"{m:>16}" for m in
          ["eat_rate", "gap_sd", "mean_trigger", "pct_very_full", "mean_reward"])
    print("\n" + hdr)
    print("-" * len(hdr))
    for regime in sorted({k[0] for k in agg}):
        for acc in ACCURACIES:
            c = agg[(regime, acc)]
            line = f"{regime:<11}{acc:>6.2f}"
            for m in ["eat_rate", "gap_sd", "mean_trigger",
                      "pct_very_full", "mean_reward"]:
                line += f"{c[m][0]:>10.3f}±{c[m][1]:.3f}"
            print(line)
        print()


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("regime", nargs="?", choices=list(REGIMES),
                    help="run one arm; omit to aggregate and plot")
    ap.add_argument("--sims", type=int, default=NUM_SIMS,
                    help="POUCT simulations per decision (default %(default)s)")
    ap.add_argument("--out", default="sweep_results.csv")
    ap.add_argument("--append", action="store_true",
                    help="append to --out instead of overwriting it")
    a = ap.parse_args()
    if a.regime:
        run_sweep(a.out, only_regime=a.regime, append=a.append, num_sims=a.sims)
        print("chunk done:", a.regime)
    else:
        rows = load_rows(a.out)
        agg = aggregate(rows)
        print_table(agg)
        plot_sweep(agg)
        print("wrote noise_sweep.png from", a.out)
