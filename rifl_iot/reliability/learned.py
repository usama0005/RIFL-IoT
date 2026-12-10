"""Learned, continuous feedback reliability.

Latent per event: F (true outcome, 1 = failure) and a corruption mode M. Observed: y (channel A, continuous),
b (channel B, binary), optionally further binary channels, and for a sparse subset the trusted outcome `ref`.

    F ~ Bernoulli(pi[context, action])
    M = clean     w.p. 1 - eps - kappa:  y ~ N(mu[action, F], s^2),    b = F flipped w.p. q
    M = fault_A   w.p. eps:              y ~ g(y),                      b = F flipped w.p. q
    M = coherent  w.p. kappa:            y ~ N(mu[action, 1-F], s^2),  b = 1-F flipped w.p. q
    g(y) = (1 - stuck_w) * [w_in * Uniform(valid range) + (1 - w_in) * Uniform[lo, hi]] + stuck_w * N(y_prev, stuck_s^2)

rho = P(M = clean | y, b, ...). Parameters are learned online (discounted soft counts, one E/M step per event).

Identifiability: q and eps are shared by all contexts while pi differs per (context, action), which is what makes two
channels sufficient (Hui-Walter), assuming conditionally independent errors with q < 0.5. A coherent flip cannot be
told apart from a clean event of the other outcome, so kappa is updated ONLY from reference events; without a
reference it stays at its (near-zero) prior and coherent corruption is not detected.

The outcome levels start from a generic prior (success high, failure low). Nothing is read from the environment
configuration or the calibration pool.
"""
import math

import numpy as np

SQRT2PI = math.sqrt(2.0 * math.pi)


def _npdf(x, m, s):
    return math.exp(-0.5 * ((x - m) / s) ** 2) / (s * SQRT2PI)


class LearnedReliability:
    def __init__(self, n_actions=4, mu_success=0.8, mu_failure=0.25, n0=1.0, s0=0.08, s_min=0.03,
                 q_prior=(1.0, 19.0), eps_prior=(1.0, 9.0), kappa_prior=(0.02, 20.0), pi_prior=(0.5, 1.5),
                 forget=0.998, lo=-2.5, hi=2.5, stuck_w=0.2, stuck_s=0.01, level_floor=0.25, n_extra=0,
                 w_in=0.8, valid=(-0.2, 1.2)):
        self.mu0 = (float(mu_success), float(mu_failure))
        self.n0, self.s0, self.s_min = float(n0), float(s0), float(s_min)
        self.g, self.lo, self.hi = float(forget), float(lo), float(hi)
        self.w_in, self.valid = float(w_in), (float(valid[0]), float(valid[1]))
        self.stuck_w, self.stuck_s, self.floor = float(stuck_w), float(stuck_s), float(level_floor)
        self.pi_prior = tuple(pi_prior)
        self.q_n = np.array(q_prior, float); self.q_0 = self.q_n.copy()            # [flipped, correct]
        self.eps_n = np.array(eps_prior, float); self.eps_0 = self.eps_n.copy()    # [fault_A, clean]
        self.kap_n = np.array(kappa_prior, float); self.kap_0 = self.kap_n.copy()  # [coherent, not], reference only
        self.extra_n = [np.array(q_prior, float) for _ in range(int(n_extra))]
        self.W = np.zeros((n_actions, 2)); self.S = np.zeros((n_actions, 2))
        self.V_w, self.V_s = 4.0, 4.0 * float(s0) ** 2                              # pooled residual variance
        self.pi_n = {}
        self.last_y = None

    # ---- current parameter estimates
    @property
    def q(self): return float(min(self.q_n[0] / self.q_n.sum(), 0.45))
    @property
    def eps(self): return float(min(self.eps_n[0] / self.eps_n.sum(), 0.8))
    @property
    def kappa(self): return float(min(self.kap_n[0] / self.kap_n.sum(), 0.6))
    @property
    def sigma(self): return max(math.sqrt(self.V_s / self.V_w), self.s_min)

    def level(self, a, f):
        return float((self.S[a, f] + self.n0 * self.mu0[f]) / (self.W[a, f] + self.n0))

    def levels(self, a):
        s, f = self.level(a, 0), self.level(a, 1)
        if s - f < 0.1:                                 # keep the two outcomes ordered
            m = 0.5 * (s + f); s, f = m + 0.05, m - 0.05
        return s, f

    def failure_prior(self, key):
        n = self.pi_n.get(key, np.array(self.pi_prior, float))
        return float(min(max(n[0] / n.sum(), 0.01), 0.99))

    # ---- one event
    def posterior(self, y, b, key, action, ref=None, extra=()):
        """3x2 array post[mode, F] (modes: clean, fault_A, coherent). Does not update anything."""
        mu = self.levels(action); s = self.sigma; q = self.q; eps = self.eps; kap = self.kappa
        v0, v1 = self.valid
        g = self.w_in / (v1 - v0) if v0 <= y <= v1 else 0.0
        g += (1 - self.w_in) / (self.hi - self.lo) if self.lo <= y <= self.hi else 0.0
        g = max(g, 1e-6)
        if self.last_y is not None:
            g = (1 - self.stuck_w) * g + self.stuck_w * _npdf(y, self.last_y, self.stuck_s)
        pi = self.failure_prior(key)
        post = np.zeros((3, 2))
        for f in (0, 1):
            if ref is not None and f != int(ref):
                continue
            pf = pi if f else 1 - pi
            for j, c in enumerate(extra):
                qj = float(min(self.extra_n[j][0] / self.extra_n[j].sum(), 0.45))
                pf *= qj if int(c) != f else 1 - qj
            pb = q if int(b) != f else 1 - q
            pb_c = q if int(b) != 1 - f else 1 - q
            post[0, f] = pf * max(1 - eps - kap, 1e-6) * _npdf(y, mu[f], s) * pb
            post[1, f] = pf * eps * g * pb
            post[2, f] = pf * kap * _npdf(y, mu[1 - f], s) * pb_c
        tot = post.sum()
        if tot <= 0 or not np.isfinite(tot):            # nothing explains the event: treat as faulty
            post[:] = 0.0
            for f in ((0, 1) if ref is None else (int(ref),)):
                post[1, f] = 1.0
            tot = post.sum()
        return post / tot

    def update(self, y, b, key, action, post, ref=None, extra=()):
        g = self.g
        pF = post.sum(axis=0); pM = post.sum(axis=1)
        # failure prior of this (context, action)
        n = self.pi_n.get(key)
        n0 = np.array(self.pi_prior, float)
        n = n0.copy() if n is None else n
        self.pi_n[key] = n0 + g * (n - n0) + np.array([pF[1], pF[0]])
        # channel-B flip rate: only over modes where b is generated from F itself
        flipped = sum(post[m, f] for m in (0, 1) for f in (0, 1) if int(b) != f)
        correct = sum(post[m, f] for m in (0, 1) for f in (0, 1) if int(b) == f)
        self.q_n = self.q_0 + g * (self.q_n - self.q_0) + np.array([flipped, correct])
        self.eps_n = self.eps_0 + g * (self.eps_n - self.eps_0) + np.array([pM[1], pM[0]])
        if ref is not None:                              # kappa is identifiable from reference events only
            self.kap_n = self.kap_0 + g * (self.kap_n - self.kap_0) + np.array([pM[2], 1 - pM[2]])
        for j, c in enumerate(extra):
            self.extra_n[j] = g * self.extra_n[j] + np.array([sum(pF[f] for f in (0, 1) if int(c) != f),
                                                             sum(pF[f] for f in (0, 1) if int(c) == f)])
        # outcome levels and residual variance
        in_range = self.valid[0] <= y <= self.valid[1]
        mu = self.levels(action)
        for f in (0, 1):
            w = float(post[0, f])
            if in_range:
                w = max(w, self.floor * float(pF[f]))    # small floor so a real level change can still be learned
            self.W[action, f] = g * self.W[action, f] + w
            self.S[action, f] = g * self.S[action, f] + w * y
            c = float(post[0, f])
            self.V_w = g * self.V_w + c
            self.V_s = g * self.V_s + c * (y - mu[f]) ** 2

    def compute(self, y, b, key=None, action=0, ref=None, extra=()):
        """Returns (rho, info). info['beta_hat'] is the posterior mean clean reward (used by the imputing learner)."""
        post = self.posterior(y, b, key, action, ref, extra)
        mu = self.levels(action)
        pF = post.sum(axis=0)
        rho = float(post[0].sum())
        info = {"p_fail": float(pF[1]), "p_fault_A": float(post[1].sum()), "p_coherent": float(post[2].sum()),
                "beta_hat": float(min(max(pF[0] * mu[0] + pF[1] * mu[1], 0.0), 1.0)),
                "q_hat": self.q, "eps_hat": self.eps, "kappa_hat": self.kappa}
        self.update(y, b, key, action, post, ref, extra)
        self.last_y = float(y)
        return rho, info
