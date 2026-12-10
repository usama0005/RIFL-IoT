"""B2: naive implicit feedback. Same LA/interface as B4, with rho=1, w=1 fixed
(alpha_t = alpha), and credit applied to the tagged origin action (DESIGN.md §8).
Optional origin-misattribution simulation (rate_per_step=0 by default -> no change)."""
import numpy as np

from rifl_iot.agents.base import Agent, Decision
from rifl_iot.agents.misattribution import resolve_origin
from rifl_iot.agents.vanilla import call_record
from rifl_iot.learning.automaton import ContextualAutomaton
from rifl_iot.llm.parse import K, parse_decision
from rifl_iot.llm.prompts import vanilla_messages

CONTEXT_NAMES = ["healthy", "degraded", "critical"]


def ctx_name(llm_context):
    return CONTEXT_NAMES[llm_context] if llm_context in (0, 1, 2) else "unknown"


class NaiveFeedbackAgent(Agent):
    name = "B2_naive"

    def __init__(self, llm, gen, system_prompt, seed, la_cfg, misattribution_cfg=None):
        self.llm, self.gen, self.system_prompt = llm, gen, system_prompt
        self.rng = np.random.default_rng(np.random.SeedSequence([int(seed), 999]))
        self.alpha = float(la_cfg["alpha"])
        extra = {}
        if "epsilon" in la_cfg:
            extra["epsilon"] = float(la_cfg["epsilon"])
        if "pursuit_eta" in la_cfg:
            extra["eta"] = float(la_cfg["pursuit_eta"])
        if "dhat_init" in la_cfg:
            extra["dhat_init"] = float(la_cfg["dhat_init"])
        for k in ("disc", "n0"):                                  # DPursuit only
            if k in la_cfg:
                extra[k] = float(la_cfg[k])
        self.ca = ContextualAutomaton(
            K, variant=la_cfg.get("variant", "LR_I"), omega=float(la_cfg.get("omega", 0.5)),
            p_min=float(la_cfg.get("p_min", 0.01)), warmup=la_cfg.get("warmup"), reset=la_cfg.get("reset"), **extra)
        pn = la_cfg.get("prior_noise") or {}                      # controlled prior quality; rate 0 = off
        self.pn_mode, self.pn_rate = pn.get("mode", "context"), float(pn.get("rate", 0.0))
        self.pn_rng = np.random.default_rng(np.random.SeedSequence([int(seed), 6060]))
        self.pn_map = {}
        self.history = {}  # origin_t -> (context_name, action)
        m = misattribution_cfg or {}
        self.misattr_rate = float(m.get("rate_per_step", 0.0))
        self.misattr_rng = np.random.default_rng(np.random.SeedSequence([int(seed), 555]))

    def prior_pick(self, cname, top):
        """The LLM pick as the learner sees it, after optional injected prior errors (LLM_ROWS).
        context: with probability rate, every pick of this context is shifted to one fixed wrong action.
        call   : each pick independently is replaced by another action with probability rate."""
        if self.pn_rate <= 0:
            return int(top)
        if self.pn_mode == "context":
            if cname not in self.pn_map:
                hit = self.pn_rng.random() < self.pn_rate
                self.pn_map[cname] = int(self.pn_rng.integers(1, K)) if hit else 0
            return int((top + self.pn_map[cname]) % K)
        hit = self.pn_rng.random() < self.pn_rate
        shift = int(self.pn_rng.integers(1, K))
        return int((top + shift) % K) if hit else int(top)

    def act(self, obs, t):
        msgs = vanilla_messages(obs.features, self.system_prompt)
        resp = self.llm.complete(msgs, **self.gen)
        p = parse_decision(resp.text)
        cname = ctx_name(p.context)
        la, forced = self.ca.begin_visit(cname, self.prior_pick(cname, p.ranking[0]))
        probs = la.p.copy()
        action = int(self.rng.choice(K, p=probs)) if forced is None else int(forced)
        self.history[t] = (cname, action)
        return Decision(action, p.context, p.ranking, probs.tolist(), [call_record(t, msgs, resp, p)])

    def receive_feedback(self, events, t):
        recs = []
        for e in events:
            origin = e["origin_t"]
            rec = {"arrival_t": t, "origin_t": origin, "used": False}
            if origin is not None and origin in self.history:
                true_delta = e["arrival_t"] - origin
                resolved = resolve_origin(origin, true_delta, self.history, self.misattr_rate, self.misattr_rng)
                cname, a = self.history.pop(resolved)
                beta = float(np.clip(e["y_A"], 0.0, 1.0))
                self.ca.get(cname).update(a, beta, self.alpha)
                self.ca.check_stall(cname)
                rec.update({"used": True, "rho": 1.0, "w": 1.0, "alpha_t": self.alpha,
                           "beta": beta, "context": cname, "action": a,
                           "origin_true": origin, "origin_resolved": resolved})
            recs.append(rec)
        return recs

    def state_snapshot(self):
        return self.ca.state_snapshot()
