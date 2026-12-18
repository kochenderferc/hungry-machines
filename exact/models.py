"""
Matrix forms of the hunger POMDP for the exact solver.

five_level(): the repo's own 5-level model, built from hunger_pomdp.py's
    model classes so the probabilities are identical to what POUCT plans with.
fine():       a 21-level version with a fixed target, linear costs whose
    hunger:fullness ratio is one parameter, Gaussian interoceptive noise, and
    an optional signal bias.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hunger_pomdp import (  # noqa: E402
    EAT, WAIT, N, HungerObservation, HungerState, ObservationModel,
    RewardModel, TransitionModel,
)

ACTIONS = [EAT, WAIT]   # index 0 = EAT, 1 = WAIT (matches exact/pbvi.c)


def five_level(accuracy, discomfort, drift_spread=0.15, eat_cost=RewardModel.EAT_COST):
    """Returns T (2,5,5), O (5,5), R (2,5) and the discomfort vector r (5,)."""
    tm, om = TransitionModel(drift_spread), ObservationModel(accuracy)
    T = np.array([[[tm.probability(HungerState(j), HungerState(i), a)
                    for j in range(N)] for i in range(N)] for a in ACTIONS])
    O = np.array([[om.probability(HungerObservation(o), HungerState(s), WAIT)
                   for o in range(N)] for s in range(N)])
    r = np.array([discomfort[i] for i in range(N)], float)
    R = np.stack([T[0] @ r + eat_cost, T[1] @ r])   # reward scored on next state
    return T, O, R, r


def fine(ratio=1.0, noise_sd=2.0, bias=0.0, levels=21, target=10, meal=4,
         drift_spread=0.15, eat_cost=0.0):
    """21-level model.

    ratio     hunger cost / fullness cost per level away from `target`
              (costs normalised so the two slopes always sum to 4/target).
    noise_sd  SD (in levels) of the Gaussian interoceptive signal.
    bias      shift of the true signal, in levels (+ reads fuller than it is).
              The agent's model of its signal is always unbiased, so it does
              not know about the bias.
    meal      levels gained per meal (±1); waiting loses 1 (±1) per step.

    Returns T, O_true, O_belief, R, r.
    """
    S = levels
    clamp = lambda i: max(0, min(S - 1, i))
    p = drift_spread
    T = np.zeros((2, S, S))
    for s in range(S):
        for d, pr in [(meal - 1, p), (meal, 1 - 2 * p), (meal + 1, p)]:
            T[0, s, clamp(s + d)] += pr
        for d, pr in [(-2, p), (-1, 1 - 2 * p), (0, p)]:
            T[1, s, clamp(s + d)] += pr
    lv = np.arange(S)

    def gaussian(shift):
        Z = np.exp(-0.5 * ((lv[None, :] - (lv[:, None] + shift)) / noise_sd) ** 2) + 1e-12
        return Z / Z.sum(1, keepdims=True)

    k_full = 4.0 / (1 + ratio)
    k_hunger = ratio * k_full
    r = -(k_hunger * np.clip(target - lv, 0, None)
          + k_full * np.clip(lv - target, 0, None)) / target
    R = np.stack([T[0] @ r + eat_cost, T[1] @ r])
    return T, gaussian(bias), gaussian(0.0), R, r


def summarize(occupancy, trigger, r, eat_cost=0.0, over=None, under=None):
    """Behavioural measures averaged over episodes (+ standard errors)."""
    S = occupancy.shape[1]
    lv = np.arange(S)
    level = occupancy @ lv
    eat = trigger.sum(1)
    out = dict(
        mean_level=level.mean(), mean_level_se=level.std(ddof=1) / np.sqrt(len(level)),
        sd_level=np.sqrt(occupancy.mean(0) @ lv ** 2 - level.mean() ** 2),
        eat_rate=eat.mean(), eat_rate_se=eat.std(ddof=1) / np.sqrt(len(eat)),
        mean_trigger=(trigger.mean(0) @ lv) / eat.mean(),
        pct_top=occupancy[:, -1].mean(), pct_bottom=occupancy[:, 0].mean(),
        mean_reward=(occupancy @ r).mean() + eat_cost * eat.mean(),
    )
    if over is not None:
        out["pct_over"] = occupancy[:, over:].sum(1).mean()
    if under is not None:
        out["pct_under"] = occupancy[:, :under + 1].sum(1).mean()
    return out
