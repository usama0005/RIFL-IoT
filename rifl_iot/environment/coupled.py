"""E8a: endogenous-state environment. The unit's condition (healthy/degraded/critical) evolves with the agent's
actions (configs/coupled_env.yaml). Common random numbers: every per-step uniform (failure, noise, corruption, delay,
missingness, cycle choice, state transition) is pre-drawn per seed and shared by all methods; trajectories still
differ across methods because actions change the state path (so no trajectory-hash equality is expected)."""
import numpy as np

from rifl_iot.environment.env import MaintenanceEnv, Observation


class CoupledEnv(MaintenanceEnv):
    def __init__(self, data, dyn, traj, fb_cfg, pools, ccfg, seed):
        super().__init__(data, dyn, traj, fb_cfg)
        self.pools, self.ccfg = pools, ccfg
        T = dyn.T
        self.u_cyc = np.random.default_rng(np.random.SeedSequence([int(seed), 5001])).random(T)
        self.u_tr = np.random.default_rng(np.random.SeedSequence([int(seed), 5002])).random(T)
        self.trans = {i: np.array(ccfg["trans"][n]) for i, n in enumerate(["healthy", "degraded", "critical"])}
        self.fail_reset = float(ccfg["fail_reset_prob"])
        self.state = int(traj["context"][0])
        self._cid = None

    def observe(self, t):
        pool = self.pools[self.state]
        self._cid = int(pool[int(self.u_cyc[t] * len(pool))])
        return Observation(t=t, cycle_id=self._cid, features=self.data.summary(self._cid))

    def step(self, t, a):
        c = self.state
        ph = self.dyn.phase_at(t)
        fail = bool(self.tr["u_fail"][t] < ph.p_fail[c, a])
        r = ph.realized_reward(a, fail)
        exp_r = ph.expected_reward(c)
        ev = self.fb.emit(t, a, fail)
        self.events.append(ev)
        if not ev.missing:
            self._pending[ev.arrival_t].append(ev)
        # transition (uses a dedicated uniform; a realised failure may force a repair)
        u = self.u_tr[t]
        nxt = int(min(np.searchsorted(np.cumsum(self.trans[c][a]), u, side="right"), 2))
        if fail and (self.u_tr[(t * 31 + 7) % len(self.u_tr)] < self.fail_reset):
            nxt = 0
        self.state = nxt
        return {"segment": 0, "phase": ph.name, "true_context": c, "cycle_id": self._cid, "fail": fail,
                "r_true": r, "r_norm": self.dyn.normalize(r), "expected_rewards": exp_r.round(6).tolist(),
                "oracle_action": int(np.argmax(exp_r)), "exp_regret": float(exp_r.max() - exp_r[a])}
