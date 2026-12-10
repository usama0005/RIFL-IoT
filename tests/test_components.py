"""Unit tests of the learner components. Run: python -m unittest discover -s tests -v"""
import json
import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "scripts"))

from rifl_iot.agents.naive_feedback import NaiveFeedbackAgent
from rifl_iot.learning.automaton import ContextualAutomaton
from rifl_iot.learning.bandits import POLICIES
from rifl_iot.learning.gate import confident, executed_distribution, gate_action
from rifl_iot.learning.offset import OffsetEstimator
from rifl_iot.reliability.learned import LearnedReliability

# success / failure reward levels of the four actions (normalised), used only to generate synthetic data
LV = np.array([[1.0, 0.41], [0.94, 0.35], [0.88, 0.29], [0.71, 0.12]])
PFAIL = {0: [0.02, 0.02, 0.01, 0.01], 1: [0.6, 0.3, 0.05, 0.01], 2: [0.95, 0.8, 0.5, 0.01]}


def stream(n, seed=0, q=0.02, eps=0.0, coherent=0.0, fault="uniform", ref_rate=0.0, shift=0.0):
    r = np.random.default_rng(seed); last = 0.5
    for _ in range(n):
        c, a = int(r.integers(3)), int(r.integers(4))
        F = int(r.random() < PFAIL[c][a])
        y = LV[a, F] + 0.03 * r.standard_normal(); b = F ^ int(r.random() < q)
        mode = "clean"; u = r.random()
        if u < eps:
            mode = "fault"
            if fault == "uniform": y = r.random()
            elif fault == "spike": y = (1.5 + r.random()) * r.choice([-1, 1])
            elif fault == "stuck": y = last
            elif fault == "jitter": y = last + 0.01 * (2 * r.random() - 1)
            elif fault == "shift": y = min(max(y + 0.4 * r.choice([-1, 1]), -0.2), 1.2)
        elif u < eps + coherent:
            mode = "coherent"; y = LV[a, 1 - F] + 0.03 * r.standard_normal(); b = 1 - b
        last = y
        ref = F if r.random() < ref_rate else None
        yield float(y + shift), int(b), (c, a), a, ref, mode, F


def run_est(est, **kw):
    out = {}
    for i, (y, b, key, a, ref, mode, F) in enumerate(stream(**kw)):
        rho, _ = est.compute(y, b, key, a, ref)
        if i > kw["n"] // 2 and ref is None: out.setdefault(mode, []).append(rho)
    return {m: float(np.mean(v)) for m, v in out.items()}




class Gate(unittest.TestCase):
    def test_rule(self):
        self.assertTrue(confident(0.9, 0.01, 0.5, 0.01, 1.0))
        self.assertFalse(confident(0.52, 0.05, 0.5, 0.05, 1.0))
        self.assertFalse(confident(None, 0.1, 0.5, 0.1, 1.0))
        self.assertFalse(confident(0.9, float("inf"), 0.5, 0.1, 1.0))

    def test_rng_only_consumed_when_test_fails(self):
        r1, r2 = np.random.default_rng(0), np.random.default_rng(0)
        self.assertEqual(gate_action(1, 1, lambda a, l: False, 0.0, r1), (1, False))
        self.assertEqual(gate_action(2, 1, lambda a, l: True, 0.0, r1), (2, True))
        self.assertEqual(r1.random(), r2.random())
        self.assertEqual(gate_action(2, 1, lambda a, l: False, 0.0, r1), (1, False))

    def test_executed_distribution_matches_sampling(self):
        p = np.array([0.4, 0.3, 0.2, 0.1]); mask = [False, False, True, False]
        d = executed_distribution(p, 0, mask, 0.1)
        r = np.random.default_rng(1)
        s = [gate_action(int(r.choice(4, p=p)), 0, lambda a, l: mask[a], 0.1, r)[0] for _ in range(20000)]
        np.testing.assert_allclose(np.bincount(s, minlength=4) / len(s), d, atol=0.012)
        self.assertAlmostEqual(d.sum(), 1.0)


class LearnedRho(unittest.TestCase):
    def test_recovers_channel_error_rates(self):
        e = LearnedReliability(forget=1.0)
        run_est(e, n=6000, q=0.10, eps=0.30)
        self.assertAlmostEqual(e.q, 0.10, delta=0.05)
        self.assertAlmostEqual(e.eps, 0.30, delta=0.08)

    def test_levels_are_learned_not_given(self):
        e = LearnedReliability()
        run_est(e, n=4000, eps=0.1)
        for a in range(4): self.assertAlmostEqual(e.level(a, 0), LV[a, 0], delta=0.06)

    def test_clean_scores_above_faults(self):
        for fault, gap in (("uniform", 0.4), ("spike", 0.8), ("stuck", 0.3), ("shift", 0.4)):
            with self.subTest(fault=fault):
                m = run_est(LearnedReliability(), n=4000, eps=0.3, fault=fault)
                self.assertGreater(m["clean"] - m["fault"], gap, (fault, m))

    def test_channel_b_error_does_not_discard_good_y(self):
        e = LearnedReliability()
        run_est(e, n=3000, q=0.02)
        y, key = float(LV[2, 0]), (0, 2)        # healthy context, typical success value, B wrongly says failure
        rho, _ = e.compute(y, 1, key, 2)
        self.assertGreater(rho, 0.2)            # the rule-based score would give kappa = 0.2

    def test_clean_data_keeps_high_weight(self):
        m = run_est(LearnedReliability(), n=3000)
        self.assertGreater(m["clean"], 0.85, m)

    def test_level_change_is_relearned(self):
        e = LearnedReliability()
        run_est(e, n=2000)
        m = run_est(e, n=3000, seed=5, shift=-0.25)     # all reward levels move: this is drift, not corruption
        self.assertGreater(m["clean"], 0.6, m)


class Reference(unittest.TestCase):
    def test_kappa_needs_a_reference(self):
        e = LearnedReliability()
        run_est(e, n=4000, coherent=0.3)
        self.assertLess(e.kappa, 0.01)

    def test_reference_reveals_coherent_corruption(self):
        e = LearnedReliability()
        m = run_est(e, n=6000, coherent=0.3, ref_rate=0.05)
        self.assertAlmostEqual(e.kappa, 0.3, delta=0.12)
        self.assertGreater(m["clean"] - m["coherent"], 0.15, m)

    def test_third_channel_helps(self):
        gaps = []
        for k in (0, 1):
            e = LearnedReliability(n_extra=k); r = np.random.default_rng(9); got = {"clean": [], "coherent": []}
            for i, (y, b, key, a, ref, mode, F) in enumerate(stream(n=5000, coherent=0.3)):
                extra = (F ^ int(r.random() < 0.05),) if k else ()
                rho, _ = e.compute(y, b, key, a, None, extra)
                if i > 2500: got[mode].append(rho)
            gaps.append(np.mean(got["clean"]) - np.mean(got["coherent"]))
        self.assertGreater(gaps[1], gaps[0], gaps)


class PriorNoise(unittest.TestCase):
    def agent(self, rate, mode, seed):
        return NaiveFeedbackAgent(None, {}, "", seed, {"alpha": 0.04, "variant": "Pursuit",
                                                        "prior_noise": {"rate": rate, "mode": mode}})

    def test_zero_rate_is_identity(self):
        a = self.agent(0.0, "context", 0)
        self.assertEqual([a.prior_pick("healthy", k) for k in range(4)], [0, 1, 2, 3])

    def test_context_mode_fraction(self):
        wrong = [self.agent(0.4, "context", s).prior_pick("healthy", 0) != 0 for s in range(2000)]
        self.assertAlmostEqual(np.mean(wrong), 0.4, delta=0.04)

    def test_call_mode_barely_moves_a_majority_vote(self):
        flipped = 0
        for s in range(400):
            a = self.agent(0.4, "call", s)
            v = np.bincount([a.prior_pick("healthy", 0) for _ in range(9)], minlength=4)
            flipped += int(v.argmax() != 0)
        self.assertLess(flipped / 400, 0.1)     # why the sweep must use context mode


class RobustUCB(unittest.TestCase):
    def test_median_ignores_outliers(self):
        pol = POLICIES["median_ucb"](2, {"c": 0.05}); r = np.random.default_rng(0); picks = []
        for _ in range(800):
            a, i = pol.select(r)
            y = (0.8 if a == 0 else 0.5) + 0.02 * r.standard_normal()
            if a == 0 and r.random() < 0.3: y = 0.0
            pol.update(a, y, 1.0, i); picks.append(a)
        self.assertGreater(np.mean(np.array(picks[-300:]) == 0), 0.9)


class Reset(unittest.TestCase):
    def make(self, reset):
        ca = ContextualAutomaton(4, variant="Pursuit", omega=0.99, reset=reset)
        ca.get("c", init_action=3)
        return ca

    def drive(self, ca, means, n=600, seed=0):
        r = np.random.default_rng(seed); picks = []
        for _ in range(n):
            la = ca.get("c"); a = int(r.choice(4, p=la.p))
            la.update(a, means[a], 0.04); ca.check_stall("c"); picks.append(a)
        return picks

    def test_off_by_default(self):
        ca = self.make(None); self.drive(ca, [0.9, 0.5, 0.4, 0.12]); self.assertEqual(ca.n_stall_resets, 0)

    def test_recovers_a_stalled_context(self):
        means = [0.2, 0.3, 0.9, 0.12]
        ca = self.make({"theta": 0.6, "patience": 20}); picks = self.drive(ca, means)
        self.assertGreaterEqual(ca.n_stall_resets, 1)
        self.assertGreater(np.mean(np.array(picks[-100:]) == 2), 0.8)

    def test_silent_when_leader_is_good(self):
        ca = ContextualAutomaton(4, variant="Pursuit", omega=0.99, reset={"theta": 0.6, "patience": 20})
        ca.get("c", init_action=0); self.drive(ca, [0.9, 0.5, 0.4, 0.12])
        self.assertEqual(ca.n_stall_resets, 0)


class Discounted(unittest.TestCase):
    def accuracy_after_swap(self, variant):
        acc = []
        for s in range(20):
            ca = ContextualAutomaton(4, variant=variant); la = ca.get("c"); r = np.random.default_rng(s)
            for t in range(1000):
                means = [0.9, 0.6, 0.5, 0.2] if t < 500 else [0.5, 0.6, 0.9, 0.2]
                a = int(r.choice(4, p=la.p)); la.update(a, means[a], 0.04)
                if t >= 800: acc.append(a == 2)
        return float(np.mean(acc))

    def test_tracks_a_swapped_best_arm_better(self):
        d, p = self.accuracy_after_swap("DPursuit"), self.accuracy_after_swap("Pursuit")
        self.assertGreater(d, p, (d, p))


class Offset(unittest.TestCase):
    def test_recovers_planted_offset(self):
        for true_k in (0, 1, 3, 5):
            with self.subTest(k=true_k):
                est = OffsetEstimator(); r = np.random.default_rng(true_k); acts = []
                for t in range(600):
                    a = int(r.integers(4)); acts.append(a); est.record_action(t, a)
                    est.add(t + true_k, LV[a, 0] + 0.03 * r.standard_normal()); est.estimate()
                self.assertEqual(est.k, true_k)





class LockInEscape(unittest.TestCase):
    def agent(self, **pc):
        from rifl_iot.agents.plus import PlusAgent
        cfg = {"gate": True, "z": 1.0, "eps": 0.02, "gamma": 0.998, "explore": "direct", "explore_z": 0.5, "explore_delta": 0.1, **pc}
        return PlusAgent("B4_plus", None, {}, "", 0, {"alpha": 0.04, "variant": "Pursuit"}, "reliable", {}, cfg)

    def feed(self, ag, a, values, b=0):
        s = ag._s("c")
        for v in values: s.decay(); s.add(a, v, 1.0, b)

    def test_bounds(self):
        from rifl_iot.learning.gate import escape, ucb
        self.assertEqual(ucb(None, float("inf"), 1.0), 1.0)
        self.assertEqual(ucb(0.95, 0.2, 1.0), 1.0)
        self.assertFalse(escape(1.0, None, 0.1))
        self.assertTrue(escape(1.0, 0.7, 0.1)); self.assertFalse(escape(0.75, 0.7, 0.1))

    def test_untried_alternative_is_tried_when_anchor_is_mediocre(self):
        ag = self.agent(); self.feed(ag, 3, [0.71] * 30)
        self.assertIn(ag._direct_escape("c", 3), (0, 1, 2))

    def test_no_exploration_when_anchor_near_maximum(self):
        ag = self.agent(); self.feed(ag, 0, [0.99] * 30)
        self.assertIsNone(ag._direct_escape("c", 0))

    def test_stops_once_alternatives_are_shown_worse(self):
        ag = self.agent(); self.feed(ag, 3, [0.71] * 30)
        for a in (0, 1, 2): self.feed(ag, a, [0.41, 0.35, 0.40, 0.38])
        self.assertIsNone(ag._direct_escape("c", 3))

    def test_keeps_a_better_alternative(self):
        ag = self.agent(); self.feed(ag, 3, [0.71] * 30); self.feed(ag, 2, [0.88] * 10)
        for a in (0, 1): self.feed(ag, a, [0.40] * 5)
        self.assertEqual(ag._direct_escape("c", 3), 2)

    def test_gap_below_delta_is_tolerated(self):
        ag = self.agent(); self.feed(ag, 1, [0.94] * 30); self.feed(ag, 0, [0.99] * 30)
        for a in (2, 3): self.feed(ag, a, [0.5] * 5)
        self.assertIsNone(ag._direct_escape("c", 1))    # documented bound: gaps under delta are not chased

    def test_off_by_default(self):
        ag = self.agent(explore="none"); self.assertEqual(ag.explore, "none")


class RelativeReset(unittest.TestCase):
    def test_fires_on_locked_mediocre_leader_and_recovers(self):
        ca = ContextualAutomaton(4, variant="Pursuit", omega=0.99, reset={"mode": "relative", "delta": 0.1, "patience": 10, "c": 0.2})
        la = ca.get("c", init_action=3); r = np.random.default_rng(0); means = [0.4, 0.5, 0.85, 0.71]; picks = []
        for _ in range(800):
            a = int(r.choice(4, p=la.p)); la.update(a, means[a], 0.04); ca.check_stall("c"); picks.append(a)
        self.assertGreaterEqual(ca.n_stall_resets, 1)
        self.assertGreater(np.mean(np.array(picks[-200:]) == 2), 0.7)


class EscapeCap(unittest.TestCase):
    def test_cap_bounds_escapes(self):
        ag = LockInEscape().agent(explore_cap=3); LockInEscape().feed(ag, 3, [0.71] * 30)
        for _ in range(3):
            for a in (0, 1, 2): ag.esc_count[("c", a)] = ag.esc_count.get(("c", a), 0) + 1
        self.assertIsNone(ag._direct_escape("c", 3))


class Building(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from rifl_iot.utils.config import load_config
        cls.cfg = load_config(os.path.join(ROOT, "configs/building_base.yaml")); cls.cfg["building"]["hours"] = 24

    def roll(self, seed, policy, cfg=None):
        from rifl_iot.environment.building import BuildingEnv
        env = BuildingEnv(cfg or self.cfg, seed); steps = []
        for t in range(env.T):
            env.observe(t); info = env.step(t, policy(t)); steps.append({"t": t, **info, "action": policy(t)})
        return env, env.finalize_steps(steps)

    def test_every_decision_gets_oracle_and_outcome(self):
        env, steps = self.roll(100, lambda t: t % 4)
        self.assertEqual(len(steps), env.T)
        self.assertTrue(all(s["oracle_action"] is not None and s["r_norm"] is not None for s in steps))

    def test_oracle_is_the_best_lookahead_reward(self):
        _, steps = self.roll(100, lambda t: 0)
        for s in steps: self.assertEqual(s["oracle_action"], int(np.argmax(s["expected_rewards"])))

    def test_closed_loop_actions_change_the_state(self):
        e1, _ = self.roll(100, lambda t: 0); e2, _ = self.roll(100, lambda t: 3)
        T1 = e1.sim.buildings[0].indoor_dry_bulb_temperature[20]; T2 = e2.sim.buildings[0].indoor_dry_bulb_temperature[20]
        self.assertGreater(T1 - T2, 0.5)

    def test_same_seed_same_noise_streams(self):
        import copy
        c = copy.deepcopy(self.cfg); c["feedback"]["noise"] = {"model": "mixed", "eta": 0.5}
        a, _ = self.roll(7, lambda t: 1, c); b, _ = self.roll(7, lambda t: 1, c)
        self.assertEqual([e.y_A for e in a.events], [e.y_A for e in b.events])
        from rifl_iot.environment.building import BuildingEnv
        c["building"]["hours"] = 720            # rate on the full stream (a 72-event episode is too noisy to test)
        self.assertAlmostEqual(np.mean(BuildingEnv(c, 7).u["corrupt"] < 0.5), 0.5, delta=0.03)

    def test_feedback_arrives_after_the_hour(self):
        env, _ = self.roll(100, lambda t: 0)
        for e in env.events: self.assertGreaterEqual(e.arrival_t, (e.origin_t // env.nb + 1) * env.nb)


class SplitEstimate(unittest.TestCase):
    def stats(self, values, flags, weights=None):
        from rifl_iot.agents.plus import _Stats
        s = _Stats(0.998)
        for i, (v, b) in enumerate(zip(values, flags)):
            w = 1.0 if weights is None else weights[i]
            s.decay(); s.add(0, v, w, b); s.add_level(0, v, w, b)
        return s

    def test_matches_mean_on_clean_data(self):
        r = np.random.default_rng(0); F = (r.random(400) < 0.3).astype(int)
        y = np.where(F, 0.35, 0.94) + 0.03 * r.standard_normal(400)
        s = self.stats(y, F); m, _ = s.split_mean_se(0); mm, _ = s.mean_se(0)
        self.assertAlmostEqual(m, mm, delta=0.02)

    def test_corrupted_a_values_do_not_move_it(self):
        r = np.random.default_rng(1); n = 400; F = np.zeros(n, int)
        y = 0.99 + 0.03 * r.standard_normal(n); bad = r.random(n) < 0.3; y[bad] = r.random(bad.sum())   # 30% replaced A
        s = self.stats(y, F); m, _ = s.split_mean_se(0); mm, _ = s.mean_se(0)
        self.assertGreater(m, 0.97); self.assertLess(mm, 0.9)

    def test_risky_action_not_preferred_by_median(self):
        r = np.random.default_rng(2); F = (r.random(400) < 0.3).astype(int)
        s = self.stats(np.where(F, 0.35, 0.94), F); m, _ = s.split_mean_se(0)
        self.assertAlmostEqual(m, 0.94 * 0.7 + 0.35 * 0.3, delta=0.03)      # not the 0.94 a plain median gives

    def test_low_weight_values_excluded_from_levels(self):
        s = self.stats([0.99] * 50 + [0.1] * 40, [0] * 90, [1.0] * 50 + [0.2] * 40)
        self.assertGreater(s.split_mean_se(0)[0], 0.98)


class FastOracle(unittest.TestCase):
    def test_fast_oracle_matches_brute_force(self):
        from rifl_iot.environment.building import BuildingEnv
        from rifl_iot.utils.config import load_config
        cfg = load_config(os.path.join(ROOT, "configs/building_base.yaml")); cfg["building"]["hours"] = 30
        env = BuildingEnv(cfg, 100); r = np.random.default_rng(0)
        for t in range(env.T - env.nb):
            env.observe(t)
            if t % env.nb == env.nb - 1:
                acts = [env.hour_actions[j] for j in range(env.nb - 1)] + [int(r.integers(4))]
                env.hour_actions[env.nb - 1] = acts[-1]
                np.testing.assert_allclose(env.lookahead(env.sim.time_step), env.lookahead_brute(env.sim.time_step, acts), atol=1e-9)
                env.step(t, acts[-1])
            else:
                env.step(t, int(r.integers(4)))


if __name__ == "__main__":
    unittest.main()
