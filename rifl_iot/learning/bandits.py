"""E5 baseline bandit policies. One policy instance per (LLM-estimated) context.
Interface: select(rng) -> (action, info); on_pull(a, info); update(a, beta, weight, info).
`weight` is the reliability weight rho (1.0 for the unweighted baselines). Rewards beta in [0,1].
"""
import math
from collections import deque

import numpy as np


def _argmax_random(v, rng):
    v = np.asarray(v, dtype=float)
    idx = np.flatnonzero(v >= v.max() - 1e-12)
    return int(idx[0]) if len(idx) == 1 else int(rng.choice(idx))


class UCB:
    """UCB with width c*sqrt(ln N / n). count_mode 'pull' = classic UCB1 (counts incremented at
    selection, means from received feedback); 'recv' = delay-aware (counts = received feedback
    only, weighted by rho when weights are used)."""

    def __init__(self, K, c=0.5, count_mode="recv"):
        self.K, self.c, self.mode = K, float(c), count_mode
        self.n = np.zeros(K)      # confidence counts
        self.nr = np.zeros(K)     # received (weighted) counts
        self.s = np.zeros(K)

    def select(self, rng):
        if self.mode == "pull":
            unplayed = np.flatnonzero(self.n == 0)
        else:
            unplayed = np.flatnonzero(self.nr <= 1e-9)
        if len(unplayed):
            return int(rng.choice(unplayed)), None
        N = max(self.n.sum() if self.mode == "pull" else self.nr.sum(), 2.0)
        cnt = self.n if self.mode == "pull" else self.nr
        mean = self.s / np.maximum(self.nr, 1e-9)
        return _argmax_random(mean + self.c * np.sqrt(math.log(N) / np.maximum(cnt, 1e-9)), rng), None

    def on_pull(self, a, info):
        if self.mode == "pull":
            self.n[a] += 1

    def update(self, a, beta, weight, info):
        self.nr[a] += weight
        self.s[a] += weight * beta


class SWUCB:
    """Sliding-window UCB over the last W received observations of this context."""

    def __init__(self, K, c=0.5, window=100):
        self.K, self.c, self.W = K, float(c), int(window)
        self.buf = deque()
        self.n = np.zeros(K)
        self.s = np.zeros(K)

    def select(self, rng):
        unplayed = np.flatnonzero(self.n <= 1e-9)
        if len(unplayed):
            return int(rng.choice(unplayed)), None
        N = max(self.n.sum(), 2.0)
        mean = self.s / self.n
        return _argmax_random(mean + self.c * np.sqrt(math.log(N) / self.n), rng), None

    def on_pull(self, a, info):
        pass

    def update(self, a, beta, weight, info):
        self.buf.append((a, beta, weight))
        self.n[a] += weight
        self.s[a] += weight * beta
        if len(self.buf) > self.W:
            a0, b0, w0 = self.buf.popleft()
            self.n[a0] -= w0
            self.s[a0] -= w0 * b0
            self.n[a0] = max(self.n[a0], 0.0)


class BetaTS:
    """Thompson sampling with Beta posteriors on y_A clipped to [0,1] (fractional successes).
    Each posterior update is scaled by `weight` (rho) for TS+rho."""

    def __init__(self, K, prior=1.0):
        self.K = K
        self.a = np.full(K, float(prior))
        self.b = np.full(K, float(prior))

    def select(self, rng):
        return int(np.argmax(rng.beta(self.a, self.b))), None

    def on_pull(self, a, info):
        pass

    def update(self, a, beta, weight, info):
        self.a[a] += weight * beta
        self.b[a] += weight * (1.0 - beta)


class Exp3P:
    """Exp3.P (Auer et al. 2002): exponential weights on importance-weighted rewards plus a
    confidence bonus beta_b/p_i. Probability at selection time is stored for the delayed update."""

    def __init__(self, K, gamma=0.05, eta=0.1, bonus=0.0):
        self.K, self.g, self.eta, self.bonus = K, float(gamma), float(eta), float(bonus)
        self.S = np.zeros(K)

    def probs(self):
        z = self.eta * (self.S - self.S.max())
        w = np.exp(z)
        return (1 - self.g) * w / w.sum() + self.g / self.K

    def select(self, rng):
        p = self.probs()
        return int(rng.choice(self.K, p=p)), p

    def on_pull(self, a, info):
        pass

    def update(self, a, beta, weight, info):
        p = info
        xhat = np.zeros(self.K)
        xhat[a] = beta / p[a]
        self.S += xhat + self.bonus / p
        # note: weight ignored (Exp3.P is the content-blind adversarial baseline)


class BARBAR:
    """BARBAR (Gupta, Koren, Talwar, COLT 2019), epoch-based, run per context with a practical
    epoch constant `lam` (the theoretical constant exceeds any horizon here; see config).
    Epoch m: arm i is played with prob n_i/n_m where n_i = ceil(lam / Delta_i^2); the epoch ends
    after n_m plays; then Delta_i is re-estimated from epoch-average rewards."""

    def __init__(self, K, lam=8.0):
        self.K, self.lam = K, float(lam)
        self.m = 1
        self.delta = np.ones(K)
        self.rbar = np.full(K, 0.5)
        self._start_epoch()

    def _start_epoch(self):
        self.ni = np.ceil(self.lam / np.maximum(self.delta, 1e-3) ** 2)
        self.nm = self.ni.sum()
        self.plays = 0
        self.rs = np.zeros(self.K)
        self.rc = np.zeros(self.K)

    def select(self, rng):
        a = int(rng.choice(self.K, p=self.ni / self.nm))
        return a, self.m

    def on_pull(self, a, info):
        self.plays += 1
        if self.plays >= self.nm:
            got = self.rc > 0
            r = np.where(got, self.rs / np.maximum(self.rc, 1), self.rbar)
            self.rbar = r
            rmax = np.max(r - self.delta)
            self.delta = np.maximum(rmax - (r + self.delta), 2.0 ** (-self.m))
            self.m += 1
            self._start_epoch()

    def update(self, a, beta, weight, info):
        if info == self.m:   # feedback from an earlier epoch is dropped
            self.rs[a] += beta
            self.rc[a] += 1


class MultiLayerAAE:
    """Multi-layer active arm elimination race (Lykouris, Mirrokni, Paes Leme, STOC 2018), run per context.
    Layer l (1..L) is sampled with probability proportional to 2^-l; each layer plays its active arms round-robin and
    eliminates an arm when its mean is below the best mean by more than 2 widths, width = c*sqrt(ln(4KL n_max)/n).
    An arm eliminated in layer l is also eliminated in every layer below it (l' < l), as in the paper.
    The executed layer is stored with the decision so delayed feedback updates the right layer."""

    def __init__(self, K, c=0.5, L=8):
        self.K, self.c, self.L = K, float(c), int(L)
        w = 2.0 ** -np.arange(1, self.L + 1); self.pl = w / w.sum()
        self.act = [set(range(K)) for _ in range(self.L)]
        self.n = np.zeros((self.L, K)); self.s = np.zeros((self.L, K)); self.pulls = np.zeros((self.L, K))

    def select(self, rng):
        l = int(rng.choice(self.L, p=self.pl)); A = sorted(self.act[l]) or list(range(self.K))
        a = min(A, key=lambda x: (self.pulls[l, x], rng.random()))
        return a, l

    def on_pull(self, a, info):
        self.pulls[info, a] += 1

    def update(self, a, beta, weight, info):
        l = info; self.n[l, a] += 1; self.s[l, a] += beta
        A = [x for x in self.act[l] if self.n[l, x] > 0]
        if not A or len(A) < len(self.act[l]): return
        mu = {x: self.s[l, x] / self.n[l, x] for x in A}
        wd = {x: self.c * math.sqrt(math.log(4 * self.K * self.L * max(self.n[l].max(), 2)) / self.n[l, x]) for x in A}
        best = max(mu[x] - wd[x] for x in A)
        for x in A:
            if mu[x] + wd[x] < best and len(self.act[l]) > 1:
                for l2 in range(0, l + 1):
                    if len(self.act[l2]) > 1: self.act[l2].discard(x)


class MedianUCB:
    """robust baseline: UCB on the median of the last `window` received rewards of each arm (a median-based
    corruption-robust index in the spirit of robust-UCB; not a reimplementation of a published algorithm)."""

    def __init__(self, K, c=0.1, window=50, min_pulls=5):
        self.K, self.c, self.min_pulls = K, float(c), int(min_pulls)   # one outlier must not retire an arm
        self.obs = [deque(maxlen=int(window)) for _ in range(K)]
        self.n = np.zeros(K)

    def select(self, rng):
        unplayed = np.flatnonzero(self.n < self.min_pulls)
        if len(unplayed):
            return int(rng.choice(unplayed)), None
        med = np.array([float(np.median(o)) for o in self.obs])
        N = max(self.n.sum(), 2.0)
        return _argmax_random(med + self.c * np.sqrt(math.log(N) / self.n), rng), None

    def on_pull(self, a, info):
        pass

    def update(self, a, beta, weight, info):
        self.obs[a].append(float(beta))
        self.n[a] += 1


POLICIES = {
    "median_ucb": lambda K, hp: MedianUCB(K, c=hp.get("c", 0.1), window=hp.get("window", 50), min_pulls=hp.get("min_pulls", 5)),
    "ucb1": lambda K, hp: UCB(K, c=hp.get("c", 0.5), count_mode="pull"),
    "ucb_delay": lambda K, hp: UCB(K, c=hp.get("c", 0.5), count_mode="recv"),
    "ucb_rho": lambda K, hp: UCB(K, c=hp.get("c", 0.5), count_mode="recv"),
    "swucb": lambda K, hp: SWUCB(K, c=hp.get("c", 0.5), window=hp.get("window", 100)),
    "ts": lambda K, hp: BetaTS(K, prior=hp.get("prior", 1.0)),
    "ts_rho": lambda K, hp: BetaTS(K, prior=hp.get("prior", 1.0)),
    "exp3p": lambda K, hp: Exp3P(K, gamma=hp.get("gamma", 0.05), eta=hp.get("eta", 0.1), bonus=hp.get("bonus", 0.0)),
    "barbar": lambda K, hp: BARBAR(K, lam=hp.get("lam", 8.0)),
    "mlaae": lambda K, hp: MultiLayerAAE(K, c=hp.get("c", 0.5), L=hp.get("L", 8)),
}
WEIGHTED = {"ucb_rho", "ts_rho"}
