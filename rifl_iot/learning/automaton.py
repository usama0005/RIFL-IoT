"""Learning Automaton update rules (DESIGN.md §7). Same interface for B2 and B4:
`update(a, beta, alpha_t, rho_w=1.0)` where beta = clip(y_A, 0, 1) and
alpha_t = alpha * rho_t * w(Delta_t) (B2 fixes rho=w=1, so alpha_t = alpha).
`rho_w` is only consumed by Pursuit's estimator learning rate (see DESIGN.md §7.3).
"""
import numpy as np


class LearningAutomaton:
    def __init__(self, K, p_min=0.01, init_p=None):
        self.K, self.p_min = K, p_min
        self.p = np.array(init_p, dtype=float) if init_p is not None else np.full(K, 1.0 / K)
        self._project()

    def _project(self):
        self.p = np.maximum(self.p, self.p_min)
        self.p /= self.p.sum()

    def update(self, a, beta, alpha_t, rho_w=1.0):
        raise NotImplementedError


class LR_I(LearningAutomaton):
    """Linear reward-inaction (S-model). p <- p + alpha_t*beta*(e_a - p)."""

    def update(self, a, beta, alpha_t, rho_w=1.0):
        e_a = np.zeros(self.K)
        e_a[a] = 1.0
        self.p = self.p + alpha_t * beta * (e_a - self.p)
        self._project()


class LR_P(LearningAutomaton):
    """Reward-penalty / epsilon-penalty (S-model). epsilon=1.0 -> LR_P, epsilon<<1 -> LR_epsilonP."""

    def __init__(self, K, epsilon=1.0, **kw):
        super().__init__(K, **kw)
        self.epsilon = float(epsilon)

    def update(self, a, beta, alpha_t, rho_w=1.0):
        e_a = np.zeros(self.K)
        e_a[a] = 1.0
        self.p = self.p + alpha_t * beta * (e_a - self.p)
        self._project()
        b_t = self.epsilon * alpha_t * (1 - beta)
        if b_t > 0:
            new_p = self.p * (1 - b_t)
            new_p += b_t / (self.K - 1)
            new_p[a] = self.p[a] * (1 - b_t)
            self.p = new_p
            self._project()


class Pursuit(LearningAutomaton):
    """EMA reward estimator + pursuit of its current argmax (DESIGN.md §7.3)."""

    def __init__(self, K, eta=0.1, dhat_init=0.5, **kw):
        super().__init__(K, **kw)
        self.eta = float(eta)
        self.d_hat = np.full(K, float(dhat_init))
        self.learn_p = True  # False during warm-up: only d_hat learns
        self.n = np.zeros(K)  # weighted update count per arm (diagnostics and the relative reset; no effect on p)

    def update(self, a, beta, alpha_t, rho_w=1.0):
        self.n[a] += rho_w
        self.d_hat[a] = self.d_hat[a] + self.eta * rho_w * (beta - self.d_hat[a])
        if not self.learn_p:
            return
        best = int(np.argmax(self.d_hat))
        e_best = np.zeros(self.K)
        e_best[best] = 1.0
        self.p = self.p + alpha_t * (e_best - self.p)
        self._project()


class DPursuit(Pursuit):
    """pursuit whose reward estimate is a discounted, reliability-weighted mean. Every update ages all arms, so an
    arm that has not been tried lately drifts back to dhat_init with weight n0 (it becomes worth trying again)."""

    def __init__(self, K, disc=0.98, n0=1.0, **kw):
        super().__init__(K, **kw)
        self.disc, self.n0, self.init = float(disc), float(n0), float(self.d_hat[0])
        self.N = np.zeros(K); self.Sx = np.zeros(K)

    def update(self, a, beta, alpha_t, rho_w=1.0):
        self.n[a] += rho_w
        self.N *= self.disc; self.Sx *= self.disc
        self.N[a] += rho_w; self.Sx[a] += rho_w * beta
        self.d_hat = (self.Sx + self.n0 * self.init) / (self.N + self.n0)
        if not self.learn_p:
            return
        e_best = np.zeros(self.K)
        e_best[int(np.argmax(self.d_hat))] = 1.0
        self.p = self.p + alpha_t * (e_best - self.p)
        self._project()


VARIANTS = {"LR_I": LR_I, "LR_P": LR_P, "LR_epsilonP": LR_P, "Pursuit": Pursuit, "DPursuit": DPursuit}
VARIANT_DEFAULTS = {"LR_P": {"epsilon": 1.0}, "LR_epsilonP": {"epsilon": 0.05}, "Pursuit": {"eta": 0.1, "dhat_init": 0.5},
                    "DPursuit": {"dhat_init": 0.5, "disc": 0.98, "n0": 1.0}}
VARIANT_EXTRA_KEYS = {"LR_I": (), "LR_P": ("epsilon",), "LR_epsilonP": ("epsilon",), "Pursuit": ("eta", "dhat_init"), "DPursuit": ("dhat_init", "disc", "n0")}


class ContextualAutomaton:
    """One LearningAutomaton per LLM condition label (healthy/degraded/critical/unknown)."""

    def __init__(self, K, variant="LR_I", omega=0.5, p_min=0.01, warmup=None, reset=None, **variant_kwargs):
        self.K, self.omega, self.p_min = K, float(omega), float(p_min)
        self.variant = variant
        merged = {**VARIANT_DEFAULTS.get(variant, {}), **variant_kwargs}
        self.kwargs = {k: merged[k] for k in VARIANT_EXTRA_KEYS[variant] if k in merged}
        self.automata = {}
        self.warmup = dict(warmup or {})
        self.warm = {}
        self.reset = dict(reset or {})          # {"theta": .., "patience": ..}; empty = off
        self.stall = {}
        self.n_stall_resets = 0
        self.last_stat = {}

    def check_stall(self, name):
        """warm restart. Call after an update. If the leading action's estimate has stayed below theta for
        `patience` consecutive updates, the context restarts from a uniform policy and fresh estimates."""
        if not self.reset:
            return False
        la = self.automata[name]
        if not hasattr(la, "d_hat") or not la.learn_p:
            return False
        if self.reset.get("mode", "stall") == "relative":
            return self._relative_reset(name, la)
        low = float(la.d_hat.max()) < float(self.reset.get("theta", 0.6))
        self.stall[name] = self.stall.get(name, 0) + 1 if low else 0
        if self.stall[name] < int(self.reset.get("patience", 20)):
            return False
        la.p = np.full(self.K, 1.0 / self.K)
        la.d_hat = np.full(self.K, float(self.reset.get("dhat_reset", 1.0)))     # optimistic: every arm gets pursued
        if hasattr(la, "N"):
            la.N[:] = 0.0; la.Sx[:] = 0.0; la.init = float(self.reset.get("dhat_reset", 1.0))
        self.stall[name] = 0
        self.n_stall_resets += 1
        return True

    def _relative_reset(self, name, la):
        """Relative trigger: the leader (argmax p) is implausibly good compared with some alternative, i.e.
        max_{a != leader} UCB_a - d_hat[leader] > delta for `patience` consecutive updates, with
        UCB_a = u_max if a was never updated, else d_hat[a] + c / sqrt(n_a). On firing, the alternatives' estimates are
        set to their upper bounds and p is moved toward uniform, so the alternatives actually get tried."""
        r = self.reset; lead = int(np.argmax(la.p))
        u = np.where(la.n > 0, la.d_hat + float(r.get("c", 0.2)) / np.sqrt(np.maximum(la.n, 1e-9)), float(r.get("u_max", 1.0)))
        u = np.minimum(u, float(r.get("u_max", 1.0)))
        u[lead] = -np.inf
        stat = float(u.max() - la.d_hat[lead])
        self.last_stat[name] = round(stat, 4)
        self.stall[name] = self.stall.get(name, 0) + 1 if stat > float(r.get("delta", 0.1)) else 0
        if self.stall[name] < int(r.get("patience", 20)):
            return False
        alt = [a for a in range(self.K) if a != lead]
        la.d_hat[alt] = np.maximum(la.d_hat[alt], u[alt])
        la.p = 0.5 * la.p + 0.5 / self.K
        la._project()
        la.n[alt] = 0.0                       # a reset arm needs fresh evidence before it can trigger again
        self.stall[name] = 0
        self.n_stall_resets += 1
        return True

    def _init_p(self, init_action):
        if init_action is None:
            return None
        p = np.full(self.K, (1 - self.omega) / self.K)
        p[init_action] += self.omega
        return p

    def get(self, context_name, init_action=None):
        if context_name not in self.automata:
            cls = VARIANTS[self.variant]
            self.automata[context_name] = cls(self.K, p_min=self.p_min,
                                              init_p=self._init_p(init_action), **self.kwargs)
        return self.automata[context_name]

    def begin_visit(self, name, top_pick):
        """Per-decision hook. Returns (automaton, forced_action or None). With warmup mode
        'none' (default) this is exactly get(name, top_pick), so the default behaviour is unchanged.
        vote : for the first k visits p = (1-omega)U + omega*q_hat (running distribution of LLM top picks);
               only d_hat learns; afterwards p is fixed to that vote and normal learning starts.
        force: for the first m*K visits pull each action m times in order; only d_hat learns;
               afterwards p = prior from the first visit's pick and normal learning starts."""
        la = self.get(name, init_action=top_pick)
        mode = self.warmup.get("mode", "none")
        if mode == "none" or not hasattr(la, "learn_p"):
            return la, None
        st = self.warm.setdefault(name, {"n": 0, "done": False, "votes": np.zeros(self.K),
                                         "pulls": np.zeros(self.K, dtype=int), "first": int(top_pick)})
        L = int(self.warmup.get("k", 5)) if mode == "vote" else int(self.warmup.get("m", 2)) * self.K
        if st["done"]:
            return la, None
        if st["n"] >= L:
            if mode == "vote":
                q = st["votes"] / st["votes"].sum()
            else:
                q = np.zeros(self.K)
                q[st["first"]] = 1.0
            la.p = (1 - self.omega) / self.K + self.omega * q
            la._project()
            la.learn_p = True
            st["done"] = True
            return la, None
        la.learn_p = False
        st["votes"][int(top_pick)] += 1
        forced = None
        if mode == "vote":
            q = st["votes"] / st["votes"].sum()
            la.p = (1 - self.omega) / self.K + self.omega * q
            la._project()
        else:
            m = int(self.warmup.get("m", 2))
            forced = int(next(a for a in range(self.K) if st["pulls"][a] < m))
            st["pulls"][forced] += 1
        st["n"] += 1
        return la, forced

    def state_snapshot(self):
        out = {c: la.p.round(4).tolist() for c, la in self.automata.items()}
        if self.reset:
            out["_reset"] = {"stat": dict(self.last_stat), "n_resets": self.n_stall_resets}
        return out
