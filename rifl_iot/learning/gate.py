"""The confidence gate of the "+" learners, as pure functions.

State per context and action a, over delivered events i that were credited to a, with weight w_i (1 for the naive
learner, rho_i for the reliability learner) and reward beta_i = clip(y_A, 0, 1). Each time the context receives an
event, all its statistics are first multiplied by gamma:

    W_a = sum gamma^age_i w_i        m_a = sum gamma^age_i w_i beta_i / W_a
    v_a = max(weighted variance, v0)
    SE_a = sqrt(v_a / n_a)           n_a = W_a ("weight", the original rule) or W_a^2 / sum(w^2) ("kish")

Decision: the pursuit automaton proposes a ~ p, the anchor l is the LLM's pick for this step.
    execute a  if a == l
    execute a  if (m_a - m_l) - z * sqrt(SE_a^2 + SE_l^2) > 0              (one-sided confidence test)
    otherwise execute a with probability eps, else l                         (exploration)
Both actions need W > 0, so an action never yet credited can only be run through eps exploration.

Optimistic escape (lock-in recovery, off by default): if the confidence test fails, a is still executed when its upper bound
beats the anchor's mean by more than delta,
    UCB_a = m_a + z_u * SE_a  (= u_max, the known maximum reward, if a has never been credited)
    execute a if UCB_a > m_l + delta.
Each alternative is therefore tried until its upper bound falls below the anchor, so a wrong prior cannot hold forever.
explore="ucb" applies this test only to the action the automaton proposed (rare once p is concentrated);
explore="direct" applies it to every alternative at every step and executes the one with the highest upper bound:
    E = {a != l : UCB_a > m_l + delta};  if E is non-empty execute argmax_{a in E} UCB_a,  else the normal gate.
explore_cap = m > 0 limits escape executions to m per (context, alternative): worst-case exploration cost is (K-1)*m
per context; afterwards only the automaton and the confidence test can move the policy.
"""
import math

import numpy as np


def confident(mean_a, se_a, mean_l, se_l, z):
    """True if a is better than l by more than z standard errors of the difference. None/inf -> False."""
    if mean_a is None or mean_l is None or not np.isfinite(se_a) or not np.isfinite(se_l):
        return False
    return (mean_a - mean_l) - z * math.sqrt(se_a * se_a + se_l * se_l) > 0


def gate_action(proposed, anchor, is_confident, eps, rng):
    """Returns (executed_action, overrode). `is_confident` is called only when proposed != anchor, and the rng is
    consumed only when the test fails (this order is part of the reproducibility contract)."""
    if proposed == anchor:
        return proposed, False
    if is_confident(proposed, anchor):
        return proposed, True
    if rng.random() >= eps:
        return anchor, False
    return proposed, False


def ucb(mean, se, z_u, u_max=1.0):
    """Upper bound of an action's value; untried actions get the known reward maximum."""
    if mean is None or not np.isfinite(se):
        return u_max
    return min(mean + z_u * se, u_max)


def escape(ucb_a, mean_l, delta):
    """True if an alternative is still plausibly better than the anchor (optimistic escape)."""
    return mean_l is not None and ucb_a > mean_l + delta


def executed_distribution(p, anchor, confident_mask, eps):
    """Exact distribution of the executed action given the automaton's p, for logging and analysis."""
    p = np.asarray(p, float)
    out = np.zeros_like(p)
    for a in range(len(p)):
        if a == anchor or confident_mask[a]:
            out[a] += p[a]
        else:
            out[a] += eps * p[a]
            out[anchor] += (1 - eps) * p[a]
    return out
