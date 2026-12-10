"""E4: B4 + switchable add-on reliability terms that can LOWER confidence on agreeing-but-wrong events.
rho_total = rho (range*stuck*agree) * rho_h (M1) * trust (M2).
M1 history plausibility: per-(context,action) running median/MAD (window 20) of accepted rewards; an event with
  |y - median| > z*max(1.48*MAD, s0) gets rho_h = kappa_h, unless k consecutive events deviate (persistence escape:
  accept, re-seed the estimate at the new level so genuine drift stays learnable).
M2 sparse trusted reference: a verified outcome arrives with a fraction of events (env-side). (a) trust: Beta(1,1)
  posteriors on the correctness of channel A (1[y<tau]==fail) and channel B (b==fail), updated on reference events;
  events where the channels agree are scaled by t_A*t_B. (b) verify: reference events themselves are exact filters:
  full weight if channel A's implied outcome matches the verified one, 0 otherwise.
M3 (third independent channel) is not implemented (no physical third signal exists for a constructed outcome)."""
from collections import deque

import numpy as np

from rifl_iot.agents.misattribution import resolve_origin
from rifl_iot.agents.rifl_iot_agent import ReliableFeedbackAgent
from rifl_iot.learning.temporal_credit import temporal_weight


class MitigatedReliableAgent(ReliableFeedbackAgent):
    name = "B4_mitigated"

    def __init__(self, llm, gen, system_prompt, seed, la_cfg, reliability_cfg=None, temporal_cfg=None,
                 misattribution_cfg=None, mit_cfg=None):
        super().__init__(llm, gen, system_prompt, seed, la_cfg, reliability_cfg, temporal_cfg, misattribution_cfg)
        mit = mit_cfg or {}
        m1, m2 = mit.get("m1", {}), mit.get("m2", {})
        self.m1_on = bool(m1.get("on", False))
        self.z, self.k = float(m1.get("z", 2.5)), int(m1.get("k", 5))
        self.kappa_h, self.s0 = float(m1.get("kappa_h", 0.2)), float(m1.get("s0", 0.05))
        self.n_min, self.win = int(m1.get("n_min", 5)), int(m1.get("win", 20))
        self.hist = {}   # (ctx, action) -> dict(mean, var, n, streak)
        self.m2_trust = bool(m2.get("trust", False))
        self.m2_verify = bool(m2.get("verify", False))
        self.tau = float(reliability_cfg.get("tau", 0.5)) if reliability_cfg else 0.5
        self.nA = np.ones(2)   # Beta(1,1): [correct, wrong] for channel A
        self.nB = np.ones(2)

    def _m1(self, key, beta):
        """Robust running estimate: median and MAD (x1.4826) of the last `win` accepted values of this
        (context, action); robust to the contamination level being tested (30-50% flipped events)."""
        st = self.hist.setdefault(key, dict(buf=deque(maxlen=self.win), dev=[], streak=0))
        if len(st["buf"]) >= self.n_min:
            v = np.fromiter(st["buf"], float)
            med = np.median(v); sig = max(1.4826 * np.median(np.abs(v - med)), self.s0)
            if abs(beta - med) > self.z * sig:
                st["streak"] += 1; st["dev"].append(beta)
                if st["streak"] >= self.k:   # persistence escape: accept, re-seed the window at the new level
                    st["buf"].clear(); st["buf"].extend(st["dev"][-self.k:]); st["dev"] = []; st["streak"] = 0
                    return 1.0
                return self.kappa_h
        st["streak"] = 0; st["dev"] = []
        st["buf"].append(beta)
        return 1.0

    def receive_feedback(self, events, t):
        recs = []
        for e in events:
            origin = e["origin_t"]
            rec = {"arrival_t": t, "origin_t": origin, "used": False}
            if origin is not None and origin in self.history:
                true_delta = e["arrival_t"] - origin
                resolved = resolve_origin(origin, true_delta, self.history, self.misattr_rate, self.misattr_rng)
                cname, a = self.history.pop(resolved)
                y_A, b = e["y_A"], e["b"]
                beta = float(np.clip(y_A, 0.0, 1.0))
                rho, comps = self.reliability.compute(y_A, b)
                rho_h, trust, ref = 1.0, 1.0, "ref_fail" in e
                if self.m1_on and rho > 0:
                    rho_h = self._m1((cname, a), beta)
                if ref:
                    f = int(e["ref_fail"]); a_ok = int((y_A < self.tau) == bool(f)); b_ok = int(b == f)
                    self.nA[0 if a_ok else 1] += 1; self.nB[0 if b_ok else 1] += 1
                    if self.m2_verify:
                        rho = rho * (1.0 if a_ok else 0.0); rho_h = 1.0
                if self.m2_trust and comps["v_agree"] == 1.0:
                    trust = float(self.nA[0] / self.nA.sum() * self.nB[0] / self.nB.sum())
                rho_eff = max(rho * rho_h * trust, self.rho_floor)
                delta = e["arrival_t"] - resolved
                w = temporal_weight(delta, self.half_life)
                alpha_t = self.alpha * rho_eff * w
                self.ca.get(cname).update(a, beta, alpha_t, rho_w=rho_eff * w)
                rec.update({"used": True, "rho": rho, "rho_h": rho_h, "trust": trust, "ref": ref,
                            "rho_eff": rho_eff, "w": w, "alpha_t": alpha_t, "beta": beta, "context": cname,
                            "action": a, "delta": delta, "origin_true": origin, "origin_resolved": resolved, **comps})
            recs.append(rec)
        return recs
