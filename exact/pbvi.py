"""
Python wrapper for exact/pbvi.c. The C file is compiled on first import with
the system C compiler (`cc`): macOS needs the Xcode command-line tools
(`xcode-select --install`), Linux needs gcc or clang. On Windows, use WSL.
"""

import ctypes
import os
import platform
import subprocess
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(_HERE, "pbvi.c")
_LIB = os.path.join(_HERE, "_pbvi" + (".dylib" if sys.platform == "darwin" else ".so"))


def _load():
    if not os.path.exists(_LIB) or os.path.getmtime(_LIB) < os.path.getmtime(_SRC):
        cc = os.environ.get("CC", "cc")
        cmd = [cc, "-O3", "-shared", "-fPIC", "-o", _LIB, _SRC, "-lm"]
        if sys.platform == "darwin":  # match Python's arch (Intel Python under Rosetta)
            cmd += ["-arch", platform.machine()]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError("could not compile exact/pbvi.c:\n" + r.stderr)
    lib = ctypes.CDLL(_LIB)
    d = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    i = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
    c = ctypes.c_int
    lib.pbvi_solve.argtypes = [c, d, d, d, ctypes.c_double, c, c, c, c, d, i, d]
    lib.pbvi_solve.restype = c
    lib.pbvi_simulate.argtypes = [c, d, d, d, d, i, c, c, c, c, c, c, d, d]
    lib.pbvi_simulate.restype = None
    return lib


_lib = _load()


def _arr(x):
    return np.ascontiguousarray(x, dtype=np.float64)


def solve(T, O, R, gamma=0.95, n_beliefs=400, iters=250, rounds=3, seed=0):
    """Near-optimal policy for a 2-action POMDP.

    T: (2, S, S), O: (S, S), R: (2, S) expected reward; action 0 = EAT.
    Returns (alpha vectors (K, S), their actions (K,), final residual).
    A residual near 0 means value iteration converged on the belief points.
    """
    T, O, R = _arr(T), _arr(O), _arr(R)
    S = T.shape[1]
    G = np.zeros((n_beliefs, S))
    act = np.zeros(n_beliefs, np.int32)
    res = np.zeros(1)
    K = _lib.pbvi_solve(S, T, O, R, gamma, n_beliefs, iters, rounds, seed, G, act, res)
    if K < 0:
        raise ValueError("too many states (max 64)")
    return G[:K].copy(), act[:K].copy(), float(res[0])


def simulate(T, O_true, alphas, actions, O_belief=None, n=2000, steps=100,
             burn=10, s0=2, seed=1):
    """Run n episodes. Returns per-episode fractions of post-burn-in steps:
    occupancy (n, S) = time in each state; trigger (n, S) = ate while in it.
    Pass O_belief to give the agent a wrong model of its signal (bias)."""
    T, O_true = _arr(T), _arr(O_true)
    O_belief = O_true if O_belief is None else _arr(O_belief)
    S = T.shape[1]
    occ = np.zeros((n, S))
    trig = np.zeros((n, S))
    _lib.pbvi_simulate(S, T, O_true, O_belief, _arr(alphas),
                       np.ascontiguousarray(actions, np.int32), len(alphas),
                       n, steps, burn, s0, seed, occ, trig)
    return occ / (steps - burn), trig / (steps - burn)
