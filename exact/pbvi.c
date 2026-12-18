/*
 * Point-based value iteration (PBVI) and fast simulation for small discrete
 * POMDPs with two actions. Used as a near-exact reference solution against
 * which the online POUCT planner can be checked, and to solve the 21-level
 * model, which is too slow for POUCT in Python.
 *
 * Conventions (row-major arrays of doubles):
 *   T[a][s][s']  transition probabilities, a in {0 = EAT, 1 = WAIT}
 *   O[s'][o]     observation probabilities; observations share the state space
 *   R[a][s]      expected immediate reward for taking a in s
 *
 * Compiled automatically by exact/pbvi.py; nothing here needs to be called
 * directly.
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define NA 2
#define MAXS 64

static uint64_t rng;

static void seed_rng(uint64_t seed) {
    rng = 88172645463325252ULL ^ ((seed + 1) * 0x9E3779B97F4A7C15ULL);
    if (rng == 0) rng = 1;
    for (int i = 0; i < 20; i++) rng ^= rng << 13, rng ^= rng >> 7, rng ^= rng << 17;
}

static double uniform(void) { /* xorshift64*, 53-bit uniform in [0, 1) */
    rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
    return ((rng * 2685821657736338717ULL) >> 11) * (1.0 / 9007199254740992.0);
}

static int sample(const double *p, int n) {
    double u = uniform(), c = 0;
    for (int i = 0; i < n; i++) { c += p[i]; if (u < c) return i; }
    for (int i = n - 1; i >= 0; i--) if (p[i] > 0) return i;   /* rounding */
    return 0;
}

/* index of the alpha vector that is best at belief b (and its value) */
static int best_vector(const double *b, const double *G, int K, int S, double *value) {
    int best = 0; double best_v = -1e300;
    for (int k = 0; k < K; k++) {
        double v = 0;
        for (int s = 0; s < S; s++) v += b[s] * G[k * S + s];
        if (v > best_v + 1e-12) { best_v = v; best = k; }
    }
    if (value) *value = best_v;
    return best;
}

/* exact Bayes filter: b'(t) ∝ O(o|t) Σ_s T(t|s,a) b(s) */
static void belief_update(double *b, int a, int o, int S, const double *T, const double *O) {
    double nb[MAXS] = {0}, z = 0;
    for (int s = 0; s < S; s++)
        if (b[s] > 0) for (int t = 0; t < S; t++) nb[t] += b[s] * T[(a * S + s) * S + t];
    for (int t = 0; t < S; t++) { nb[t] *= O[t * S + o]; z += nb[t]; }
    if (z < 1e-300) { for (int t = 0; t < S; t++) b[t] = 1.0 / S; return; }  /* impossible obs */
    for (int t = 0; t < S; t++) b[t] = nb[t] / z;
}

/*
 * Solve. Writes up to n_beliefs alpha vectors to G (n_beliefs x S) and their
 * actions to act; returns the number K of vectors. *residual is the largest
 * change in value at any belief point in the last backup (convergence check).
 * Round 0 uses random beliefs; later rounds add beliefs actually reached by
 * the current policy (with 15% random actions for coverage).
 */
int pbvi_solve(int S, const double *T, const double *O, const double *R, double gamma,
               int n_beliefs, int max_iters, int rounds, int seed,
               double *G, int *act, double *residual) {
    if (S > MAXS) return -1;
    seed_rng(seed);
    int nb = n_beliefs;
    double *B = malloc(sizeof(double) * nb * S);            /* belief points */
    double *V = malloc(sizeof(double) * nb);                /* value at each point */
    double *Gn = malloc(sizeof(double) * nb * S);           /* next alpha set */
    double *Q = malloc(sizeof(double) * NA * S * nb * S);   /* projected vectors */
    int *choice = malloc(sizeof(int) * nb * (S + 1));       /* (vector per obs, action) */
    int *actn = malloc(sizeof(int) * nb);

    double rmin = 1e300;
    for (int i = 0; i < NA * S; i++) if (R[i] < rmin) rmin = R[i];
    int K = 1;                                              /* pessimistic start */
    for (int s = 0; s < S; s++) G[s] = rmin / (1 - gamma);
    act[0] = 0;
    for (int i = 0; i < nb; i++) {
        double z = 0;
        for (int s = 0; s < S; s++) { B[i * S + s] = pow(uniform(), 6); z += B[i * S + s]; }
        for (int s = 0; s < S; s++) B[i * S + s] /= z;
        V[i] = rmin / (1 - gamma);
    }
    *residual = 0;

    for (int r = 0; r < rounds; r++) {
        if (r > 0) {  /* replace 80% of points with beliefs the policy reaches */
            int i = nb / 5;
            while (i < nb) {
                double b[MAXS];
                for (int s = 0; s < S; s++) b[s] = 1.0 / S;
                int st = sample(b, S);
                for (int t = 0; t < 60 && i < nb; t++) {
                    int a = uniform() < 0.15 ? (uniform() < 0.5) : act[best_vector(b, G, K, S, 0)];
                    st = sample(T + (a * S + st) * S, S);
                    int o = sample(O + st * S, S);
                    belief_update(b, a, o, S, T, O);
                    if (uniform() < 0.3) { memcpy(B + i * S, b, sizeof(double) * S); i++; }
                }
            }
            for (int j = 0; j < nb; j++) best_vector(B + j * S, G, K, S, V + j);
        }
        for (int it = 0; it < max_iters; it++) {
            /* Q[a][o][k][s] = gamma * Σ_t T(t|s,a) O(o|t) G_k(t) */
            for (int a = 0; a < NA; a++)
                for (int o = 0; o < S; o++)
                    for (int k = 0; k < K; k++) {
                        double *q = Q + (((long)a * S + o) * K + k) * S;
                        for (int s = 0; s < S; s++) {
                            const double *tr = T + (a * S + s) * S, *g = G + k * S;
                            double z = 0;
                            for (int t = 0; t < S; t++) z += tr[t] * O[t * S + o] * g[t];
                            q[s] = gamma * z;
                        }
                    }
            int K2 = 0; double maxd = 0;
            for (int i = 0; i < nb; i++) {
                const double *b = B + i * S;
                double best_v = -1e300; int c[MAXS + 1], cbest[MAXS + 1];
                for (int a = 0; a < NA; a++) {
                    double v = 0;
                    for (int s = 0; s < S; s++) v += b[s] * R[a * S + s];
                    c[S] = a;
                    for (int o = 0; o < S; o++) {
                        double z;
                        c[o] = best_vector(b, Q + ((long)a * S + o) * K * S, K, S, &z);
                        v += z;
                    }
                    if (v > best_v) { best_v = v; memcpy(cbest, c, sizeof(int) * (S + 1)); }
                }
                double d = fabs(best_v - V[i]); if (d > maxd) maxd = d;
                V[i] = best_v;
                int dup = 0;   /* keep one vector per distinct choice */
                for (int j = 0; j < K2 && !dup; j++)
                    dup = !memcmp(choice + j * (S + 1), cbest, sizeof(int) * (S + 1));
                if (!dup) {
                    memcpy(choice + K2 * (S + 1), cbest, sizeof(int) * (S + 1));
                    int a = cbest[S];
                    for (int s = 0; s < S; s++) {
                        double v = R[a * S + s];
                        for (int o = 0; o < S; o++) v += Q[(((long)a * S + o) * K + cbest[o]) * S + s];
                        Gn[K2 * S + s] = v;
                    }
                    actn[K2++] = a;
                }
            }
            memcpy(G, Gn, sizeof(double) * K2 * S);
            memcpy(act, actn, sizeof(int) * K2);
            K = K2; *residual = maxd;
            if (maxd < 1e-5) break;
        }
    }
    free(B); free(V); free(Gn); free(Q); free(choice); free(actn);
    return K;
}

/*
 * Simulate n episodes with the policy (G, act). O_true generates the signals;
 * O_belief is the observation model the agent uses to update its belief, so
 * O_true != O_belief gives an agent that does not know its signal is biased.
 * occupancy[e][s]: steps after burn-in that episode e ended in state s
 * trigger[e][s]:   steps after burn-in that episode e chose EAT while in s
 */
void pbvi_simulate(int S, const double *T, const double *O_true, const double *O_belief,
                   const double *G, const int *act, int K, int n, int steps, int burn,
                   int s0, int seed, double *occupancy, double *trigger) {
    seed_rng(1000003ULL + seed);
    memset(occupancy, 0, sizeof(double) * n * S);
    memset(trigger, 0, sizeof(double) * n * S);
    for (int e = 0; e < n; e++) {
        double b[MAXS];
        for (int s = 0; s < S; s++) b[s] = 1.0 / S;   /* uninformed prior */
        int st = s0;
        for (int t = 0; t < steps; t++) {
            int a = act[best_vector(b, G, K, S, 0)], pre = st;
            st = sample(T + (a * S + st) * S, S);
            int o = sample(O_true + st * S, S);
            belief_update(b, a, o, S, T, O_belief);
            if (t >= burn) {
                occupancy[e * S + st] += 1;
                if (a == 0) trigger[e * S + pre] += 1;
            }
        }
    }
}
