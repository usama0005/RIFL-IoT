"""RIFL-IoT+: three switchable add-ons on top of the shared pursuit learner, applied identically to the
naive (B2+), blind-mask (B5+) and reliability-weighted (B4+) feedback weights. Temporal credit is off (h = infinity, E7).

AG  LLM-anchored confidence gate (conservative improvement): the executed action is the LLM's top pick for this step
    unless the learner's sampled action is confidently better on weight-discounted, feedback-weighted evidence
    (mean difference minus z standard errors > 0); otherwise the sampled alternative is executed only with
    exploration probability eps. With uninformative feedback the agent therefore falls back to the LLM.
CD  change detection with re-anchoring: a two-sided Page-Hinkley test per context on residuals of FULL-weight events
    (weight == 1, so events the reliability check down-weights cannot trigger it); on alarm the context's policy
    returns to the LLM vote prior and its gate statistics are cleared.
DB  reference-calibrated debiasing (needs the sparse trusted reference, mitigation.m2.ref_rate): the outcome-flip rate
    q of channel B is estimated from reference events; each action's failure probability is unbiased as
    (pi - q)/(1 - 2q) from its rate of b = 1 and recombined with its success/failure reward levels; standard errors are
    inflated by 1/(1 - 2q), so as q -> 0.5 (no information) the gate never passes and the agent stays on the LLM."""
import math

import numpy as np

from rifl_iot.agents.base import Decision
from rifl_iot.agents.naive_feedback import NaiveFeedbackAgent, ctx_name
from rifl_iot.agents.vanilla import call_record
from rifl_iot.learning.gate import confident, escape, gate_action, ucb
from rifl_iot.learning.offset import OffsetEstimator
from rifl_iot.llm.parse import K, parse_decision
from rifl_iot.llm.prompts import vanilla_messages
from rifl_iot.reliability.estimator import ReliabilityEstimator
from rifl_iot.reliability.learned import LearnedReliability


class _Stats:
    """Discounted, weighted per-action statistics for one context."""
    def __init__(self, gamma, se_mode="weight"):
        self.g = gamma; self.se_mode = se_mode
        self.Q = np.zeros(K)                                              # discounted sum of squared weights
        self.W = np.zeros(K); self.S = np.zeros(K); self.S2 = np.zeros(K)
        self.Ws = np.zeros(K); self.Ss = np.zeros(K); self.Wf = np.zeros(K); self.Sf = np.zeros(K)   # split by b
        self.ph_pos = 0.0; self.ph_neg = 0.0
        self.lv = [([], []) for _ in range(K)]      # recent A values per action, split by b (escape_est="split")

    def split_mean_se(self, a, v0=0.01, keep=100, w_min=0.5):
        """Robust value for the escape test: failure rate from channel B (weighted, discounted counts) combined with
        the MEDIAN of channel-A values within each outcome. Corrupted A values cannot move a median unless they are
        the majority of that outcome's samples. Returns (None, None) for an untried action."""
        if self.W[a] < 1e-9: return None, None
        pi = self.Wf[a] / max(self.W[a], 1e-9)
        ok, bad = self.lv[a]
        Ls = float(np.median(ok)) if ok else None; Lf = float(np.median(bad)) if bad else None
        if Ls is None and Lf is None: return self.mean_se(a)
        if Ls is None: Ls = Lf
        if Lf is None: Lf = Ls
        m = Ls + (Lf - Ls) * pi
        n = max(self.W[a], 1e-9)
        se = math.sqrt((Ls - Lf) ** 2 * pi * (1 - pi) / n + v0 / n)
        return m, se

    def add_level(self, a, beta, w, b, keep=100, w_min=0.5):
        if w < w_min: return
        lst = self.lv[a][1 if b else 0]; lst.append(float(beta))
        if len(lst) > keep: del lst[0]

    def decay(self):
        for a in ("W", "S", "S2", "Ws", "Ss", "Wf", "Sf"):
            setattr(self, a, getattr(self, a) * self.g)
        self.Q = self.Q * self.g * self.g

    def add(self, a, beta, w, b):
        self.Q[a] += w * w
        self.W[a] += w; self.S[a] += w * beta; self.S2[a] += w * beta * beta
        if b: self.Wf[a] += w; self.Sf[a] += w * beta
        else: self.Ws[a] += w; self.Ss[a] += w * beta

    def mean_se(self, a, q=None, drop=None, v0=0.01):
        if self.W[a] < 1e-9: return None, None
        m = self.S[a] / self.W[a]; v = max(self.S2[a] / self.W[a] - m * m, v0); n = self.W[a] if self.se_mode == "weight" else self.W[a] ** 2 / max(self.Q[a], 1e-18)
        se = math.sqrt(v / max(n, 1e-9))
        if q is None: return m, se
        # debiased: success level, failure level (pooled drop if unseen), unbiased failure probability
        Ls = self.Ss[a] / self.Ws[a] if self.Ws[a] > 1e-9 else m
        Lf = self.Sf[a] / self.Wf[a] if self.Wf[a] > 1e-9 else Ls - drop
        pi = self.Wf[a] / max(self.W[a], 1e-9); den = 1.0 - 2.0 * q
        if den <= 0.05: return m, float("inf")
        p = min(max((pi - q) / den, 0.0), 1.0)
        return Ls + (Lf - Ls) * p, se / den


class PlusAgent(NaiveFeedbackAgent):
    def __init__(self, method, llm, gen, system_prompt, seed, la_cfg, weight_mode, reliability_cfg=None,
                 plus_cfg=None, mask_cfg=None, misattribution_cfg=None):
        super().__init__(llm, gen, system_prompt, seed, la_cfg, misattribution_cfg)
        self.name = method; self.mode = weight_mode
        rc = reliability_cfg or {}
        self.reliability = ReliabilityEstimator(tau=float(rc.get("tau", 0.5)), kappa=float(rc.get("kappa", 0.2)),
                                                y_lo=float(rc.get("y_lo", -0.2)), y_hi=float(rc.get("y_hi", 1.2)), components=tuple(rc.get("components", ("range", "stuck", "agree"))), win_k=int(rc.get("win_k", 0)), win_std=float(rc.get("win_std", 0.012)))
        mc = mask_cfg or {}
        self.rho_low, self.p_low = float(mc.get("rho_low", 0.2)), float(mc.get("p_low", 0.5))
        self.mask_rng = np.random.default_rng(np.random.SeedSequence([int(seed), 777]))
        pc = plus_cfg or {}
        self.ag = bool(pc.get("gate", True)); self.z = float(pc.get("z", 2.0)); self.eps = float(pc.get("eps", 0.1))
        self.gamma = float(pc.get("gamma", 0.995)); self.cd = bool(pc.get("cd", False))
        self.cd_lam = float(pc.get("cd_lambda", 3.0)); self.cd_delta = float(pc.get("cd_delta", 0.05))
        self.db = bool(pc.get("debias", False)); self.tau = float(rc.get("tau", 0.5))
        self.gate_rng = np.random.default_rng(np.random.SeedSequence([int(seed), 8888]))
        self.st = {}; self.refB = np.array([1.0, 1.0])  # Beta for channel-B flip: [wrong, right] (prior 1,1)
        self.anchor_mode = pc.get("anchor", "llm"); self.anchor = {}
        self.burst_eps = float(pc.get("burst_eps", 0.4)); self.burst_len = int(pc.get("burst_len", 30)); self.burst_left = {}
        self.n_resets = 0; self.n_override = 0
        self.full_history = {}
        self.se_mode = pc.get("se_mode", "weight")
        # lock-in recovery: optimistic escape in the gate (explore: "ucb"); off by default
        self.explore = pc.get("explore", "none"); self.z_u = float(pc.get("explore_z", 1.0))
        self.delta = float(pc.get("explore_delta", 0.05)); self.u_max = float(pc.get("u_max", 1.0))
        self.n_escape = 0; self.diag = {}
        self.cap = int(pc.get("explore_cap", 0)); self.esc_count = {}
        self.esc_est = pc.get("escape_est", "mean")       # "mean" (as selected before) or "split" (robust)     # cap on escape executions per (context, action); 0 = none
        self.cd_min_w = float(pc.get("cd_min_weight", 0.999))
        # learned continuous reliability (weight_mode "learned")
        self.learned = LearnedReliability(**(rc.get("learned") or {})) if weight_mode == "learned" else None
        self.impute = bool(pc.get("impute", False))
        # optional constant clock-offset correction
        oc = pc.get("offset") or {}
        self.offset = OffsetEstimator(**{k: v for k, v in oc.items() if k != "enabled"}) if oc.get("enabled") else None

    def _s(self, c):
        if c not in self.st: self.st[c] = _Stats(self.gamma, self.se_mode)
        return self.st[c]

    def _q(self):
        return float(self.refB[0] / self.refB.sum()) if self.db else None

    def _drop(self):
        d = []
        for s in self.st.values():
            for a in range(K):
                if s.Ws[a] > 1 and s.Wf[a] > 1: d.append(s.Ss[a] / s.Ws[a] - s.Sf[a] / s.Wf[a])
        return float(np.median(d)) if d else 0.6

    def _confident(self, c, a, l):
        s = self._s(c); q, dr = self._q(), (self._drop() if self.db else None)
        ma, sa = s.mean_se(a, q, dr); ml, sl = s.mean_se(l, q, dr)
        return confident(ma, sa, ml, sl, self.z)

    def _escape(self, c, a, l):
        """Optimistic escape test; also records the trigger statistic for the step log."""
        if self.explore != "ucb": return False
        s = self._s(c); ma, sa = s.mean_se(a); ml, _ = s.mean_se(l)
        u = ucb(ma, sa if sa is not None else float("inf"), self.z_u, self.u_max)
        go = escape(u, ml, self.delta)
        self.diag[c] = {"anchor": int(l), "alt": int(a), "ucb_alt": round(u, 4),
                        "mean_anchor": None if ml is None else round(ml, 4), "escape": bool(go)}
        return go

    def _direct_escape(self, c, l):
        """explore='direct': the alternative with the highest upper bound if it beats the anchor's mean by delta."""
        s = self._s(c); est = s.split_mean_se if self.esc_est == "split" else s.mean_se
        ml, _ = est(l)
        if ml is None: return None
        best, bu = None, -1.0
        for a in range(K):
            if a == l: continue
            if self.cap and self.esc_count.get((c, a), 0) >= self.cap: continue
            ma, sa = est(a)
            u = ucb(ma, sa if sa is not None else float("inf"), self.z_u, self.u_max)
            if u > bu: best, bu = a, u
        if best is None: return None
        go = escape(bu, ml, self.delta)
        self.diag[c] = {"anchor": int(l), "alt": int(best), "ucb_alt": round(bu, 4), "mean_anchor": round(ml, 4),
                        "stat": round(bu - ml, 4), "escape": bool(go)}
        return best if go else None

    def _gate_test(self, c, a, l):
        if self._confident(c, a, l): return True
        if self._escape(c, a, l):
            self.n_escape += 1; return True
        return False

    def state_snapshot(self):
        out = self.ca.state_snapshot()
        if self.explore != "none":
            out["_gate"] = {"diag": dict(self.diag), "n_escape": self.n_escape, "n_override": self.n_override}
        return out

    def act(self, obs, t):
        msgs = vanilla_messages(obs.features, self.system_prompt)
        resp = self.llm.complete(msgs, **self.gen); pd = parse_decision(resp.text)
        cname = ctx_name(pd.context); top = self.prior_pick(cname, pd.ranking[0])
        la, forced = self.ca.begin_visit(cname, top)
        probs = la.p.copy()
        a = int(self.rng.choice(K, p=probs)) if forced is None else int(forced)
        warm = self.ca.warm.get(cname, {}).get("done", True)
        eff = probs
        if self.ag and forced is None and warm and self.anchor_mode == "incumbent":
            st = self.ca.warm.get(cname)
            anc = self.anchor.get(cname)
            if anc is None:
                anc = self.anchor[cname] = int(np.argmax(st["votes"])) if st is not None and st["votes"].sum() > 0 else top
            if self.burst_left.get(cname, 0) > 0:
                self.burst_left[cname] -= 1
                if self.gate_rng.random() < self.burst_eps: a = int(self.gate_rng.integers(K))
                elif a != anc:
                    a = anc
            elif a != anc:
                if self._confident(cname, a, anc):
                    self.n_override += 1; self.anchor[cname] = a
                elif self.gate_rng.random() >= self.eps:
                    a = anc
            eff = np.full(K, self.eps / K); eff[self.anchor[cname]] += 1 - self.eps
        elif self.ag and forced is None and warm and (a != top or self.anchor_mode == "vote"):
            if self.anchor_mode == "vote":
                st = self.ca.warm.get(cname)
                if cname not in self.anchor:
                    self.anchor[cname] = int(np.argmax(st["votes"])) if st is not None and st["votes"].sum() > 0 else top
                anc = self.anchor[cname]
                if a != anc:
                    if self._confident(cname, a, anc): self.n_override += 1
                    elif self.gate_rng.random() >= self.eps: a = anc
                eff = np.full(K, self.eps / K); eff[anc] += 1 - self.eps
            else:
                a, over = gate_action(a, top, lambda x, y: self._gate_test(cname, x, y), self.eps, self.gate_rng)
                self.n_override += int(over)
            eff = probs * self.eps; eff[top] += 1 - eff.sum()
        if self.explore == "direct" and self.ag and forced is None and warm and self.anchor_mode == "llm":
            if not (a != top and self._confident(cname, a, top)):     # a confident override stands as it is
                alt = self._direct_escape(cname, top)
                if alt is not None:
                    a = alt; self.n_escape += 1
                    self.esc_count[(cname, alt)] = self.esc_count.get((cname, alt), 0) + 1
        self.history[t] = (cname, a)
        if self.offset is not None: self.offset.record_action(t, a); self.full_history[t] = (cname, a)
        return Decision(a, pd.context, pd.ranking, list(map(float, eff)), [call_record(t, msgs, resp, pd)])

    def _weight(self, e):
        if self.mode == "naive": return 1.0, {}
        if self.mode == "blind": return (self.rho_low if self.mask_rng.random() < self.p_low else 1.0), {}
        return self.reliability.compute(e["y_A"], e["b"])

    def _score_event(self, e, cname, a):
        """(weight, beta, diagnostics) of one credited event."""
        beta = float(np.clip(e["y_A"], 0.0, 1.0))
        if self.mode != "learned":
            rho, comps = self._weight(e)
            return rho, beta, comps
        extra = (e["c"],) if "c" in e else ()
        rho, info = self.learned.compute(float(e["y_A"]), int(e["b"]), (cname, a), a, e.get("ref_fail"), extra)
        if self.impute:                     # use the posterior mean clean reward at full weight
            return 1.0, info["beta_hat"], {"rho_posterior": rho, **info}
        return rho, beta, info

    def _reset(self, c):
        st = self.ca.warm.get(c)
        if st is not None and st["votes"].sum() > 0:
            q = st["votes"] / st["votes"].sum(); la = self.ca.get(c)
            la.p = (1 - self.ca.omega) / K + self.ca.omega * q; la._project()
        self.st[c] = _Stats(self.gamma, self.se_mode); self.n_resets += 1
        if self.anchor_mode == "incumbent": self.burst_left[c] = self.burst_len

    def receive_feedback(self, events, t):
        recs = []
        for e in events:
            origin = e["origin_t"]; rec = {"arrival_t": t, "origin_t": origin, "used": False}
            source = self.history
            if self.offset is not None and origin is not None:
                self.offset.add(origin, e["y_A"])
                origin = origin - self.offset.estimate(); source = self.full_history
                rec["offset_hat"] = self.offset.k
            if origin is not None and origin in source:
                cname, a = source.pop(origin)
                rho, beta, comps = self._score_event(e, cname, a)
                if "ref_fail" in e:
                    self.refB[0 if int(e["b"]) != int(e["ref_fail"]) else 1] += 1
                self.ca.get(cname).update(a, beta, self.alpha * rho, rho_w=rho)
                s = self._s(cname)
                if self.cd and rho >= self.cd_min_w and s.W[a] >= 5:
                    x = beta - s.S[a] / s.W[a]
                    s.ph_pos = max(0.0, s.ph_pos + x - self.cd_delta); s.ph_neg = max(0.0, s.ph_neg - x - self.cd_delta)
                    if max(s.ph_pos, s.ph_neg) > self.cd_lam:
                        self._reset(cname); s = self._s(cname)
                s.decay(); s.add(a, beta, rho, int(e["b"])); s.add_level(a, beta, rho, int(e["b"]))
                self.ca.check_stall(cname)
                rec.update({"used": True, "rho": rho, "w": 1.0, "beta": beta, "context": cname, "action": a,
                            "origin_true": origin, "origin_resolved": origin, "resets": self.n_resets, **comps})
            recs.append(rec)
        return recs


class VoteOnlyAgent(NaiveFeedbackAgent):
    """B0_vote control: the vote prior with NO learning. Per context, the first k visits accumulate the LLM's top picks;
    the executed action is always the running majority vote (deterministic). Feedback is ignored.
    Separates what the vote prior contributes from what feedback learning contributes."""
    name = "B0_vote"

    def act(self, obs, t):
        msgs = vanilla_messages(obs.features, self.system_prompt)
        resp = self.llm.complete(msgs, **self.gen); pd = parse_decision(resp.text)
        cname = ctx_name(pd.context); top = self.prior_pick(cname, pd.ranking[0])
        st = self.ca.warm.setdefault(cname, {"n": 0, "done": False, "votes": np.zeros(K), "pulls": np.zeros(K, dtype=int), "first": top})
        if st["n"] < int(self.ca.warmup.get("k", 9)):
            st["votes"][top] += 1; st["n"] += 1
        a = int(np.argmax(st["votes"]))
        self.history[t] = (cname, a)
        return Decision(a, pd.context, pd.ranking, [1.0 if i == a else 0.0 for i in range(K)], [call_record(t, msgs, resp, pd)])

    def receive_feedback(self, events, t):
        return [{"arrival_t": t, "origin_t": e["origin_t"], "used": False} for e in events]
