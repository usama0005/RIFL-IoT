"""closed-loop building-cooling environment on CityLearn 2023 (LSTM indoor-temperature dynamics).

Decision = one building-hour. Each hour the agent decides, building by building, the cooling level
    A0 OFF (0), A1 LOW (1/3), A2 MEDIUM (2/3), A3 HIGH (full nominal heat-pump power);
storage devices are held at 0. After all buildings have decided, the simulator advances one hour; the next indoor
temperature depends on the action, so the state is endogenous (closed loop).

True context (evaluation only), from deviation d = T_in - T_setpoint before the decision:
    0 "overcooled" d < -1,   1 "comfortable" |d| <= 1,   2 "warm" d > 1.
Reward of a decision (computed by the environment, never shown to agents):
    r = 1 - w_e * E / E_max - w_c * min(v / v_max, 1)
E = cooling electricity of the hour (kWh), v = comfort violation outside the band (degC), counted only when occupied.
Oracle (evaluation only): myopic one-step lookahead. The simulator is cloned and each of the 4 levels is tried for
this building (other buildings at the actions the agent chose), the best immediate reward is the oracle action.

Feedback channels for a decision (delivered after the hour, plus delay):
    A  y_A  = r + sigma_A * noise                 (metered energy + zone temperature sensor -> score)
    B  b    = violation flag, flipped w.p. e_B   (separate comfort / occupant sensor)
    C  c    = violation flag, flipped w.p. e_C   (second zone sensor, the optional third channel; key "c")
Corruptions (same names as the hydraulic suites) act on these channels with per-seed common random numbers, so every
method sees identical noise for the same seed.
"""
import copy
import warnings
from collections import defaultdict
from dataclasses import asdict, dataclass

import numpy as np

warnings.filterwarnings("ignore")

LEVELS = (0.0, 1 / 3, 2 / 3, 1.0)
CTX_NAMES = ("overcooled", "comfortable", "warm")


@dataclass
class BObservation:
    t: int
    cycle_id: int
    features: dict


@dataclass
class BEvent:
    origin_t: int
    delay: int
    arrival_t: int
    missing: bool
    y_A: float
    b: int
    c: int
    fail_true: int
    r_norm_true: float
    corrupted_A: bool
    corruption_type: str

    def public(self, third):
        p = {"origin_t": self.origin_t, "arrival_t": self.arrival_t, "y_A": self.y_A, "b": self.b}
        if third:
            p["c"] = self.c
        return p

    def record(self):
        return asdict(self)


SYSTEM_PROMPT = """You are an HVAC supervisory assistant for a small portfolio of buildings. Each decision sets the cooling level of one building for the next hour.

You get: hour period, occupancy, the indoor temperature deviation from the cooling setpoint (degC, positive = warmer than setpoint), its trend over the last hour, and the outdoor temperature. Occupants are comfortable within about 2 degC of the setpoint. Energy costs money; cooling an empty or already cold building wastes energy.

Task:
1. Assess the thermal condition as exactly one of: overcooled, comfortable, warm.
2. Rank ALL four actions from best to worst for the next hour:
A0 OFF: no cooling.
A1 LOW: one third of cooling capacity.
A2 MEDIUM: two thirds of cooling capacity.
A3 HIGH: full cooling capacity.

Respond with ONLY a JSON object:
{"condition": "overcooled|comfortable|warm", "ranking": ["A?", "A?", "A?", "A?"], "rationale": "<at most 25 words>"}"""


def quantize(x, step):
    return round(round(float(x) / step) * step, 2)


class BuildingEnv:
    def __init__(self, cfg, seed):
        from citylearn.citylearn import CityLearnEnv
        import torch
        torch.set_num_threads(1)          # the LSTM is tiny; many threads per process cost 12x in parallel runs
        b = cfg["building"]
        self.w_e, self.w_c = float(b.get("w_e", 0.4)), float(b.get("w_c", 0.6))
        self.v_max, self.band = float(b.get("v_max", 3.0)), float(b.get("band", 2.0))
        hours = int(b.get("hours", 720))
        start = 0
        if b.get("window") == "seeded":
            total = int(b.get("total_hours", 2208))
            start = 24 * ((int(seed) * 7) % max((total - hours) // 24, 1))
        kw = {"central_agent": True}
        if b.get("window") == "seeded":
            kw.update(simulation_start_time_step=start, simulation_end_time_step=start + hours - 1)
        self.sim = CityLearnEnv(b["dataset"], **kw)
        self.sim.reset()
        self.nb = len(self.sim.buildings)
        self.H = min(hours, self.sim.time_steps - 1)
        self.T = self.H * self.nb
        self.start = start
        self.E_max = max(float(bd.cooling_device.nominal_power) for bd in self.sim.buildings)
        self.anames = self.sim.action_names[0]
        fb = cfg["feedback"]
        self.sigma, self.e_B, self.e_C = float(fb["sigma_A"]), float(fb["e_B"]), float(fb.get("e_C", 0.05))
        self.third = bool(fb.get("third_channel", False))
        n = fb["noise"]
        self.model, self.eta = n.get("model", "mixed"), float(n.get("eta", 0.0))
        self.miss, self.D = float(fb["missing"]["rate"]), int(fb.get("delay", 0))
        r = np.random.default_rng(np.random.SeedSequence([int(seed), 2026]))     # common random numbers per seed
        N = self.T
        self.u = {k: r.random(N) for k in ("corrupt", "err_B", "err_C", "missing", "delay", "spike", "replace", "sign", "type")}
        self.epsA = r.standard_normal(N)
        self._u_ref, self._ref_rate = None, 0.0
        self.pending = defaultdict(list)
        self.events = []
        self.hour_actions = {}
        self.last_y = None
        self.prev_T = [None] * self.nb
        self.outcome = {}          # decision t -> oracle and outcome fields (filled when its hour completes)
        self._pending_info = {}

    # ---- runner interface
    def set_trusted_ref(self, seed, rate):
        self._ref_rate = float(rate)
        if rate > 0:
            self._u_ref = np.random.default_rng(np.random.SeedSequence([int(seed), 31337])).random(self.T)

    def _bstate(self, i):
        bd = self.sim.buildings[i]; h = self.sim.time_step
        Tin = float(bd.indoor_dry_bulb_temperature[h]); sp = float(bd.indoor_dry_bulb_temperature_cooling_set_point[h])
        occ = float(bd.occupant_count[h]); out = float(bd.weather.outdoor_dry_bulb_temperature[h])
        hour = int(bd.energy_simulation.hour[h])
        prev = float(bd.indoor_dry_bulb_temperature[h - 1]) if h > 0 else Tin
        return Tin, sp, occ, out, hour, Tin - prev

    def true_context(self, i):
        Tin, sp, *_ = self._bstate(i); d = Tin - sp
        return 0 if d < -1 else (2 if d > 1 else 1)

    def observe(self, t):
        i = t % self.nb
        Tin, sp, occ, out, hour, trend = self._bstate(i)
        period = ("night", "morning", "afternoon", "evening")[(hour % 24) // 6]
        f = {"period": period, "occupants": int(min(occ, 3)), "deviation_C": quantize(max(min(Tin - sp, 6), -6), 0.5),
             "trend_C_per_h": "falling" if trend < -0.3 else ("rising" if trend > 0.3 else "steady"),
             "outdoor_C": quantize(out, 2.0)}
        user = ("Building state:\n" + "\n".join(f"{k}: {v}{'+' if k == 'occupants' and v == 3 else ''}" for k, v in f.items()))
        f["_messages"] = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]
        return BObservation(t=t, cycle_id=i, features=f)

    def _reward(self, sim, i, h):
        bd = sim.buildings[i]
        E = float(bd.cooling_electricity_consumption[h])
        Tin = float(bd.indoor_dry_bulb_temperature[h + 1]) if h + 1 < len(bd.indoor_dry_bulb_temperature) else float(bd.indoor_dry_bulb_temperature[h])
        sp = float(bd.indoor_dry_bulb_temperature_cooling_set_point[h + 1 if h + 1 < len(bd.indoor_dry_bulb_temperature_cooling_set_point) else h])
        occ = float(bd.occupant_count[min(h + 1, len(bd.occupant_count) - 1)])
        v = max(0.0, abs(Tin - sp) - self.band) if occ > 0 else 0.0
        r = 1.0 - self.w_e * min(E / self.E_max, 1.0) - self.w_c * min(v / self.v_max, 1.0)
        return float(r), int(v > 0), E, v

    def lookahead(self, h):
        """vals[j][k]: building j's reward if it runs level k this hour. One clone per level with ALL buildings at
        that level: buildings' thermal states and energy use are independent, so this equals trying k for one
        building with the others at any action (unit test I7Building.test_fast_oracle_matches_brute_force)."""
        vals = [[0.0] * 4 for _ in range(self.nb)]
        for k in range(4):
            sim = copy.deepcopy(self.sim); sim.step(self._act_vector([k] * self.nb))
            for j in range(self.nb):
                vals[j][k] = self._reward(sim, j, h)[0]
        return vals

    def lookahead_brute(self, h, acts):
        vals = []
        for j in range(self.nb):
            row = []
            for k in range(4):
                sim = copy.deepcopy(self.sim); tr = list(acts); tr[j] = k
                sim.step(self._act_vector(tr)); row.append(self._reward(sim, j, h)[0])
            vals.append(row)
        return vals

    def _act_vector(self, acts):
        vec = [0.0] * len(self.anames); k = 0
        for j, n in enumerate(self.anames):
            if n.startswith("cooling_device"):
                vec[j] = LEVELS[acts[k]]; k += 1
        return [vec]

    def step(self, t, a):
        i = t % self.nb; h = self.sim.time_step
        ctx = self.true_context(i)
        self.hour_actions[i] = int(a)
        info = {"segment": 0, "phase": "B", "true_context": ctx, "cycle_id": i, "fail": False, "r_true": None,
                "r_norm": None, "expected_rewards": None, "oracle_action": None, "exp_regret": None}
        self._pending_info[t] = info
        if i < self.nb - 1:
            return info
        # all buildings decided: lookahead oracle per building, then advance the simulator
        acts = [self.hour_actions[j] for j in range(self.nb)]
        look = []
        allv = self.lookahead(h)
        for j in range(self.nb):
            vals = allv[j]
            tj = t - (self.nb - 1) + j
            inf = self._pending_info.pop(tj)
            inf["expected_rewards"] = [round(v, 6) for v in vals]
            inf["oracle_action"] = int(np.argmax(vals)); inf["exp_regret"] = float(max(vals) - vals[acts[j]])
            self.outcome[tj] = {"expected_rewards": inf["expected_rewards"], "oracle_action": inf["oracle_action"],
                                "exp_regret": inf["exp_regret"]}
            look.append(vals)
        self.sim.step(self._act_vector(acts))
        for j in range(self.nb):
            tj = t - (self.nb - 1) + j
            r, viol, E, v = self._reward(self.sim, j, h)
            ev = self._emit(tj, acts[j], r, viol, look[j])
            self.events.append(ev)
            if not ev.missing:
                self.pending[ev.arrival_t].append(ev)
            res = {"fail": bool(viol), "r_true": r, "r_norm": r, "energy_kwh": E, "violation_C": v}
            self.outcome[tj].update(res)
            if tj == t:
                info.update(res)
        return info

    def finalize_steps(self, steps):
        """Fills outcome fields of decisions whose hour completed after they were logged."""
        for s in steps:
            if s["t"] in self.outcome:
                s.update(self.outcome[s["t"]])
            if s["oracle_action"] is not None:
                s["correct"] = int(s["action"] == s["oracle_action"])
        return steps

    def _emit(self, t, a, r, viol, vals):
        u = self.u
        y = r + self.sigma * self.epsA[t]
        b = viol ^ int(u["err_B"][t] < self.e_B)
        c = viol ^ int(u["err_C"][t] < self.e_C)
        corrupted, ctype = False, "none"
        flip_y = r + (-self.w_c * 0.5 if not viol else self.w_c * 0.5) + self.sigma * self.epsA[t]
        if u["corrupt"][t] < self.eta:
            corrupted = True; m = self.model
            if m == "mixed":
                ctype = ("flip", "spike", "stuck", "replace")[int(u["type"][t] * 4)]
            elif m == "mixed_hard":
                ctype = ("inrange_shift", "jitter_stuck", "channelB_indep", "replace")[int(u["type"][t] * 4)]
            elif m == "correlated":
                ctype = "correlated_flip"
            elif m == "targeted_A":
                ctype = "targeted_A"
            else:
                raise ValueError(m)
            if ctype == "stuck" and self.last_y is None: ctype = "replace"
            if ctype in ("flip", "correlated_flip"):
                y = flip_y
                if ctype == "correlated_flip": b = 1 - b; c = 1 - c
            elif ctype == "spike":
                y = (1.5 + u["spike"][t]) * (1 if u["sign"][t] < 0.5 else -1)
            elif ctype == "stuck":
                y = self.last_y
            elif ctype == "replace":
                y = float(u["replace"][t])
            elif ctype == "inrange_shift":
                y = float(min(max(y + (0.4 if u["sign"][t] < 0.5 else -0.4), -0.2), 1.2))
            elif ctype == "jitter_stuck":
                y = float((self.last_y if self.last_y is not None else y) + 0.01 * (2 * u["spike"][t] - 1))
            elif ctype == "channelB_indep":
                b = 1 - b
            elif ctype == "targeted_A":          # action-aware, channel A only: best action looks worst, others look best
                orc = int(np.argmax(vals))
                y = (min(vals) if a == orc else max(vals)) + self.sigma * self.epsA[t]
        self.last_y = float(y)
        d = 0 if self.D <= 0 else int(np.ceil(self.D / 2) + min(int(u["delay"][t] * (self.D + 1)), self.D))
        hour_end = (t // self.nb + 1) * self.nb             # first decision after this hour completes
        return BEvent(origin_t=t, delay=d, arrival_t=hour_end + d * self.nb, missing=bool(u["missing"][t] < self.miss),
                      y_A=float(y), b=int(b), c=int(c), fail_true=int(viol), r_norm_true=float(r),
                      corrupted_A=corrupted, corruption_type=ctype)

    def deliver(self, t):
        due = [k for k in self.pending if k <= t]
        evs = sorted((e for k in due for e in self.pending.pop(k)), key=lambda e: e.origin_t)
        pub = [e.public(self.third) for e in evs]
        if self._ref_rate > 0:
            for e, p in zip(evs, pub):
                if self._u_ref[e.origin_t] < self._ref_rate:
                    p["ref_fail"] = int(e.fail_true)
        return evs, pub

    def delivered(self, ev):
        return (not ev.missing) and ev.arrival_t < self.T


class BuildingStubLLM:
    """Rule-based stand-in for pipeline tests only (no GPU): condition from the deviation, fixed ranking per condition."""
    model_id = "building-stub"
    RANK = {"overcooled": ["A0", "A1", "A2", "A3"], "comfortable": ["A1", "A0", "A2", "A3"], "warm": ["A3", "A2", "A1", "A0"]}

    def complete(self, messages, **gen):
        import json, re
        from rifl_iot.llm.base import LLMResponse
        m = re.search(r"deviation_C: ([-\d.]+)", messages[-1]["content"])
        d = float(m.group(1)) if m else 0.0
        cond = "overcooled" if d < -1 else ("warm" if d > 1 else "comfortable")
        return LLMResponse(json.dumps({"condition": cond, "ranking": self.RANK[cond], "rationale": "stub"}), 0, 0, 0.0, cached=True)
