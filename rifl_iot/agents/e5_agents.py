"""E5 baselines: per-context bandit agents, and LLM-free context estimation.

BanditAgent: context from the (cached) LLM estimate or from a non-LLM classifier; action from a
per-context bandit policy; feedback credited to the tagged origin (same path as B2/B4).
`ucb_rho`/`ts_rho` weight updates by the same reliability rho as B4 (learner-agnostic test).
ClfNaiveAgent / ClfReliableAgent: B2 / B4 logic with classifier contexts and no LLM prior (omega=0)."""
import numpy as np

from rifl_iot.agents.base import Agent, Decision
from rifl_iot.agents.misattribution import resolve_origin
from rifl_iot.agents.naive_feedback import NaiveFeedbackAgent, ctx_name
from rifl_iot.agents.rifl_iot_agent import ReliableFeedbackAgent
from rifl_iot.agents.vanilla import call_record
from rifl_iot.learning.bandits import POLICIES, WEIGHTED
from rifl_iot.llm.parse import K, parse_decision
from rifl_iot.llm.prompts import vanilla_messages
from rifl_iot.reliability.estimator import ReliabilityEstimator
from rifl_iot.environment.dataset import SENSORS, STATS

# classifier is trained once per process on the calibration pool (set by the runner)
_CLF = {}


def feature_vector(features):
    return np.array([features[s][st] for s in SENSORS for st in STATS], dtype=float)


class ContextClassifier:
    """Calibration-pool-only context classifier on the same 15 summary features the LLM sees.
    kind: 'centroid' (nearest class centroid) or 'logreg' (L2 multinomial logistic regression)."""

    def __init__(self, X, y, kind="logreg", l2=1e-2, iters=500, lr=0.5):
        self.kind = kind
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        Z = (X - self.mu) / self.sd
        self.C = np.stack([Z[y == c].mean(0) for c in range(3)])
        if kind == "logreg":
            W = np.zeros((Z.shape[1], 3)); b = np.zeros(3); Y = np.eye(3)[y]
            for _ in range(iters):
                P = self._softmax(Z @ W + b)
                G = (P - Y) / len(Z)
                W -= lr * (Z.T @ G + l2 * W); b -= lr * G.sum(0)
            self.W, self.b = W, b

    @staticmethod
    def _softmax(a):
        a = a - a.max(1, keepdims=True); e = np.exp(a)
        return e / e.sum(1, keepdims=True)

    def predict(self, X):
        Z = (np.atleast_2d(X) - self.mu) / self.sd
        if self.kind == "centroid":
            return np.argmin(((Z[:, None, :] - self.C[None]) ** 2).sum(2), axis=1)
        return np.argmax(Z @ self.W + self.b, axis=1)


def train_classifier(data, calib_idx, kind):
    X = np.stack([feature_vector(data.summary(int(i))) for i in calib_idx])
    return ContextClassifier(X, data.context[calib_idx], kind=kind)


def set_classifier(clf):
    _CLF["clf"] = clf


def clf_context(features):
    return int(_CLF["clf"].predict(feature_vector(features))[0])


class BanditAgent(Agent):
    def __init__(self, method, llm, gen, system_prompt, seed, hp, reliability_cfg=None,
                 context_source="llm", misattribution_cfg=None):
        self.name = method
        self.kind = method.replace("E5_", "")
        self.llm, self.gen, self.system_prompt = llm, gen, system_prompt
        self.rng = np.random.default_rng(np.random.SeedSequence([int(seed), 4242]))
        self.hp = hp or {}
        self.src = context_source
        self.pols = {}
        self.history = {}
        self.weighted = self.kind in WEIGHTED
        if self.weighted:
            rc = reliability_cfg or {}
            self.reliability = ReliabilityEstimator(tau=float(rc.get("tau", 0.5)),
                                                    kappa=float(rc.get("kappa", 0.2)),
                                                    components=tuple(rc.get("components", ("range", "stuck", "agree"))))
        m = misattribution_cfg or {}
        self.misattr_rate = float(m.get("rate_per_step", 0.0))
        self.misattr_rng = np.random.default_rng(np.random.SeedSequence([int(seed), 555]))

    def _pol(self, cname):
        if cname not in self.pols:
            self.pols[cname] = POLICIES[self.kind](K, self.hp)
        return self.pols[cname]

    def act(self, obs, t):
        calls, ranking = [], []
        if self.src == "llm":
            msgs = vanilla_messages(obs.features, self.system_prompt)
            resp = self.llm.complete(msgs, **self.gen)
            p = parse_decision(resp.text)
            ctx, ranking = p.context, p.ranking
            calls = [call_record(t, msgs, resp, p)]
        else:
            ctx = clf_context(obs.features)
        cname = ctx_name(ctx)
        pol = self._pol(cname)
        a, info = pol.select(self.rng)
        pol.on_pull(a, info)
        self.history[t] = (cname, a, info)
        probs = [1.0 if i == a else 0.0 for i in range(K)] if info is None or self.kind != "exp3p" else list(info)
        return Decision(int(a), ctx, ranking, probs, calls)

    def receive_feedback(self, events, t):
        recs = []
        for e in events:
            origin = e["origin_t"]
            rec = {"arrival_t": t, "origin_t": origin, "used": False}
            if origin is not None and origin in self.history:
                true_delta = e["arrival_t"] - origin
                resolved = resolve_origin(origin, true_delta, self.history, self.misattr_rate, self.misattr_rng)
                cname, a, info = self.history.pop(resolved)
                beta = float(np.clip(e["y_A"], 0.0, 1.0))
                rho = 1.0
                if self.weighted:
                    rho, comps = self.reliability.compute(e["y_A"], e["b"])
                    rec.update(comps)
                self._pol(cname).update(a, beta, rho, info)
                rec.update({"used": True, "rho": rho, "w": 1.0, "beta": beta, "context": cname,
                            "action": a, "delta": e["arrival_t"] - resolved,
                            "origin_true": origin, "origin_resolved": resolved})
            recs.append(rec)
        return recs

    def state_snapshot(self):
        return {}


class _ClfMixin:
    """Replace the LLM call by the classifier; no prior (top pick is a dummy, omega must be 0)."""

    def act(self, obs, t):
        ctx = clf_context(obs.features)
        cname = ctx_name(ctx)
        la, forced = self.ca.begin_visit(cname, 0)
        probs = la.p.copy()
        action = int(self.rng.choice(K, p=probs)) if forced is None else int(forced)
        self.history[t] = (cname, action)
        return Decision(action, ctx, [], probs.tolist(), [])


class ClfNaiveAgent(_ClfMixin, NaiveFeedbackAgent):
    name = "B2_noLLM"


class ClfReliableAgent(_ClfMixin, ReliableFeedbackAgent):
    name = "B4_noLLM"
