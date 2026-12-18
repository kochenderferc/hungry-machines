"""
21-level experiment: cost ratio x interoceptive noise, plus signal bias and
robustness checks, all solved near-exactly (exact/pbvi.c).

Satiety 0..20, target 10. Meals add ~4 levels, waiting loses ~1.
"Over-full" = level 15 or more; "under-fed" = level 5 or less.

    python fine_sweep.py --workers 4   # ~5 min on 2 cores -> fine_sweep_results.csv

Conditions
  grid        ratio in {1, 1.5, 2, 3, 5} x noise SD in {0.5, 1, 2, 3, 4, 6}
  bias        ratio in {1, 3}, noise SD 2, bias in {-3, -1.5, +1.5, +3}
  robustness  ratio 3, noise SD {0.5, 6}, with meal 3 or 6, more drift
              (0.30), or an eating cost of -0.5
"""

import argparse
from multiprocessing import Pool

import pandas as pd

from exact import models, pbvi

TARGET, OVER, UNDER = 10, 15, 5


def conditions():
    out = []
    for ratio in (1, 1.5, 2, 3, 5):
        for sd in (0.5, 1, 2, 3, 4, 6):
            out.append(dict(set="grid", ratio=ratio, noise_sd=sd))
    for ratio in (1, 3):
        for bias in (-3, -1.5, 1.5, 3):
            out.append(dict(set="bias", ratio=ratio, noise_sd=2, bias=bias))
    for extra in (dict(meal=3), dict(meal=6), dict(drift_spread=0.3), dict(eat_cost=-0.5)):
        for sd in (0.5, 6):
            out.append(dict(set="robustness", ratio=3, noise_sd=sd, **extra))
    return out


def run(cond):
    k = {key: v for key, v in cond.items() if key != "set"}
    T, O_true, O_belief, R, r = models.fine(target=TARGET, **k)
    G, act, res = pbvi.solve(T, O_belief, R, gamma=0.95, n_beliefs=300, iters=120, rounds=3)
    occ, trig = pbvi.simulate(T, O_true, G, act, O_belief=O_belief,
                              n=1500, steps=300, burn=100, s0=TARGET)
    s = models.summarize(occ, trig, r, eat_cost=k.get("eat_cost", 0.0), over=OVER, under=UNDER)
    return dict(cond, n_vectors=len(G), residual=res, **s)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    with Pool(a.workers) as pool:
        df = pd.DataFrame(pool.map(run, conditions(), chunksize=1))
    df.to_csv("fine_sweep_results.csv", index=False)
    g = df[df.set == "grid"]
    for m in ["mean_level", "pct_over", "pct_under", "sd_level"]:
        print(f"\n{m} (rows: hunger:fullness cost ratio, columns: noise SD)")
        print(g.pivot(index="ratio", columns="noise_sd", values=m).round(3).to_string())
    print("\n", df[df.set != "grid"].drop(columns=[c for c in df if c.endswith("_se")])
          .round(3).to_string(index=False))
    print("\nlargest residual:", round(df.residual.max(), 4),
          " largest SE of mean level:", round(df.mean_level_se.max(), 4))
