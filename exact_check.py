"""
Near-exact solution of the repo's 5-level model, as a reference for POUCT.

For each cost table and accuracy, solves the POMDP with point-based value
iteration (exact/pbvi.c) and simulates 4,000 episodes with the same horizon,
burn-in and start state as sweep.py. Takes about 15 s.

    python exact_check.py        # -> exact_five_level.csv + printed table
"""

import pandas as pd

from exact import models, pbvi
from hunger_pomdp import RewardModel
from sweep import ACCURACIES, REGIMES

if __name__ == "__main__":
    rows = []
    for regime, table in REGIMES.items():
        for acc in ACCURACIES:
            T, O, R, r = models.five_level(acc, table)
            G, act, res = pbvi.solve(T, O, R, gamma=0.95, n_beliefs=400, iters=250)
            occ, trig = pbvi.simulate(T, O, G, act, n=4000, steps=100, burn=10, s0=2)
            s = models.summarize(occ, trig, r, eat_cost=RewardModel.EAT_COST)
            rows.append(dict(regime=regime, accuracy=acc, n_vectors=len(G), residual=res,
                             eat_rate=s["eat_rate"], mean_trigger=s["mean_trigger"],
                             pct_very_full=s["pct_top"], pct_starving=s["pct_bottom"],
                             mean_reward=s["mean_reward"]))
    df = pd.DataFrame(rows)
    df.to_csv("exact_five_level.csv", index=False)
    print(df.round(4).to_string(index=False))
    print("\nlargest residual:", df.residual.max(), "(near 0 = converged)")
