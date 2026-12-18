"""
Draft paper figure from planner_check_results.csv, exact_five_level.csv and
fine_sweep_results.csv  ->  paper_figure.png

  a  Noise effect on satiety-at-eating (symmetric costs, 5-level model) by
     POUCT search budget, with the near-exact solution as the reference.
  b  21-level model: mean satiety vs noise for each hunger:fullness cost ratio.
  c  21-level model, equal costs: noise widens satiety, bias shifts its mean.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 9,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlelocation": "left", "savefig.dpi": 400,
                     "savefig.bbox": "tight"})

pc = pd.read_csv("planner_check_results.csv")
ex = pd.read_csv("exact_five_level.csv")
fs = pd.read_csv("fine_sweep_results.csv")

fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.7))
fig.subplots_adjust(wspace=0.55)

# a -------------------------------------------------------------------------
a = ax[0]
sym = pc[pc.regime == "symmetric"]
budgets = sorted(sym.sims.unique())
gaps, cis = [], []
for s in budgets:
    lo = sym[(sym.sims == s) & (sym.accuracy == 0.45)].mean_trigger
    hi = sym[(sym.sims == s) & (sym.accuracy == 0.95)].mean_trigger
    gaps.append(lo.mean() - hi.mean())
    cis.append(1.96 * np.sqrt(lo.var() / len(lo) + hi.var() / len(hi)))
e = ex[ex.regime == "symmetric"].set_index("accuracy").mean_trigger
gaps.append(e[0.45] - e[0.95])
cis.append(0)
x = np.arange(len(gaps))
a.axhline(0, color="#6B6B6B", lw=0.8)
a.errorbar(x, gaps, yerr=cis, fmt="o", color="#1F4E79", ms=4, capsize=2, lw=1)
a.set_xticks(x)
a.set_xticklabels([f"{s:,}" for s in budgets] + ["Near-\nexact"])
a.set_xlabel("POUCT searches per decision")
a.set_ylabel("Shift in satiety when eating\n(noisy minus clean, levels)")
a.set_title("Noise effect vs\nplanner search")

# b -------------------------------------------------------------------------
b = ax[1]
g = fs[fs.set == "grid"]
colors = {1: "#6B6B6B", 1.5: "#D9A441", 2: "#C77C11", 3: "#B5402A", 5: "#6B1D1D"}
for ratio, d in g.groupby("ratio"):
    d = d.sort_values("noise_sd")
    b.plot(d.noise_sd, d.mean_level, "o-", ms=3, lw=1.3, color=colors.get(ratio, "k"))
    b.text(d.noise_sd.iloc[-1] + 0.25, d.mean_level.iloc[-1], f"{ratio:g}:1",
           va="center", fontsize=7, color=colors.get(ratio, "k"))
b.set_xlim(0, 7.6)
b.set_xlabel("Signal noise (SD, levels)")
b.set_ylabel("Mean satiety (target = 10)")
b.set_title("Noise raises satiety only\nif hunger costs more")
b.text(0.3, b.get_ylim()[1], "Hunger : fullness cost", fontsize=7, va="top")

# c -------------------------------------------------------------------------
c = ax[2]
n1 = g[g.ratio == 1].sort_values("noise_sd")
b1 = fs[(fs.set == "bias") & (fs.ratio == 1)].sort_values("bias")
c.plot(n1.sd_level, n1.mean_level, "o-", ms=3, lw=1.3, color="#1F4E79", label="More noise")
c.plot(b1.sd_level, b1.mean_level, "D--", ms=3, lw=1.3, color="#B5402A",
       label="Biased signal")
c.set_xlabel("Variability of satiety (SD)")
c.set_ylabel("Mean satiety (target = 10)")
c.set_title("Noise and bias leave\ndifferent signatures")
c.legend(frameon=False, fontsize=7, loc="upper right")

for axis, letter in zip(ax, "abc"):
    axis.text(-0.32, 1.12, letter, transform=axis.transAxes, fontweight="bold", fontsize=10)

fig.savefig("paper_figure.png")
print("wrote paper_figure.png")
