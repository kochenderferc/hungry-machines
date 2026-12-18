"""
Does POUCT's answer depend on its search budget?

Runs the repo's own pomdp_py POUCT agent (simulate.run_episode) on the
cleanest and noisiest signal at several search budgets, and reports the
noisy-minus-clean difference for each outcome with a 95% CI. If a noise
effect shrinks toward the exact solution (exact_check.py) as the budget
grows, it came from the planner's limited search, not from the model.

    python planner_check.py                       # symmetric, 400/1000/4000 sims
    python planner_check.py --regimes symmetric matched_asymmetric --workers 6

Cost: one episode takes roughly (sims / 400) x 6 s. The default run is
2 accuracies x 30 seeds x (400 + 1000 + 4000) sims ~ 80 CPU-minutes per
regime; --workers splits that across cores. Results are appended
episode-by-episode to the CSV, so an interrupted run can be resumed.
"""

import argparse
import csv
import os
from multiprocessing import Pool

import numpy as np
from scipy import stats

from simulate import run_episode, summarize
from sweep import REGIMES

METRICS = ["eat_rate", "mean_trigger", "pct_very_full", "pct_starving", "mean_reward"]
HI, LO = 0.95, 0.45


def one(job):
    regime, sims, acc, seed = job
    log = run_episode(accuracy=acc, steps=100, seed=seed, num_sims=sims,
                      discomfort=REGIMES[regime])
    s = summarize(log, "")
    return dict(regime=regime, sims=sims, accuracy=acc, seed=seed,
                **{m: float(s[m]) for m in METRICS})


def report(path):
    rows = list(csv.DictReader(open(path)))
    for r in rows:
        for k in ["sims", "seed"]:
            r[k] = int(r[k])
        for k in ["accuracy"] + METRICS:
            r[k] = float(r[k])
    print(f"\nnoisy ({LO}) minus clean ({HI}), mean and Welch 95% CI\n")
    for regime in sorted({r["regime"] for r in rows}):
        print(regime)
        for sims in sorted({r["sims"] for r in rows if r["regime"] == regime}):
            line = f"  {sims:>6} sims "
            for m in METRICS:
                a = np.array([r[m] for r in rows if (r["regime"], r["sims"], r["accuracy"]) == (regime, sims, LO)])
                b = np.array([r[m] for r in rows if (r["regime"], r["sims"], r["accuracy"]) == (regime, sims, HI)])
                if len(a) < 2 or len(b) < 2:
                    continue
                va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
                df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
                half = stats.t.ppf(0.975, df) * np.sqrt(va + vb)
                line += f" {m}={a.mean() - b.mean():+.4f}±{half:.4f}"
            print(line)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--regimes", nargs="+", default=["symmetric"], choices=list(REGIMES))
    ap.add_argument("--sims", nargs="+", type=int, default=[400, 1000, 4000])
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--out", default="planner_check_results.csv")
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args()

    if not a.report_only:
        done = set()
        if os.path.exists(a.out):
            done = {(r["regime"], int(r["sims"]), float(r["accuracy"]), int(r["seed"]))
                    for r in csv.DictReader(open(a.out))}
        jobs = [(g, s, acc, seed) for s in sorted(a.sims) for g in a.regimes
                for acc in (HI, LO) for seed in range(a.seeds)
                if (g, s, acc, seed) not in done]
        print(f"{len(jobs)} episodes to run on {a.workers} workers")
        new = not os.path.exists(a.out)
        with open(a.out, "a", newline="") as f, Pool(a.workers) as pool:
            w = csv.DictWriter(f, fieldnames=["regime", "sims", "accuracy", "seed"] + METRICS)
            if new:
                w.writeheader()
            for i, row in enumerate(pool.imap_unordered(one, jobs), 1):
                w.writerow(row)
                f.flush()
                if i % 10 == 0 or i == len(jobs):
                    print(f"  {i}/{len(jobs)}", flush=True)
    report(a.out)
