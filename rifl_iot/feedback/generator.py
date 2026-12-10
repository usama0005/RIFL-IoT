"""Environment-side implicit feedback emission and corruption (DESIGN.md §4).

Ground-truth flags are kept on the event for evaluation; agents only receive `public()`.
"""
import math
from dataclasses import asdict, dataclass

CORRUPTION_TYPES = ("flip", "spike", "stuck", "replace")


@dataclass
class FeedbackEvent:
    origin_t: int
    delay: int
    arrival_t: int
    missing: bool
    y_A: float
    b: int
    # ground truth (never shown to agents)
    fail_true: int
    r_norm_true: float
    corrupted_A: bool
    corruption_type: str
    conflict: bool
    faulty_channel: str

    def public(self, tagged):
        return {"origin_t": self.origin_t if tagged else None, "arrival_t": self.arrival_t,
                "y_A": self.y_A, "b": self.b}

    def record(self):
        return asdict(self)


def sample_delay(D, u):
    if D <= 0:
        return 0
    lo, hi = math.ceil(D / 2), math.floor(3 * D / 2)
    return lo + min(int(u * (hi - lo + 1)), hi - lo)


class FeedbackGenerator:
    def __init__(self, fb_cfg, dyn, traj):
        self.cfg, self.dyn, self.tr = fb_cfg, dyn, traj
        self.sigma = float(fb_cfg["sigma_A"])
        self.e_B = float(fb_cfg["e_B"])
        self.noise_model = fb_cfg["noise"]["model"]
        self.eta = float(fb_cfg["noise"]["eta"])
        self.q = float(fb_cfg["conflict_q"])
        self.m = float(fb_cfg["missing"]["rate"])
        if fb_cfg["missing"]["model"] != "mcar":
            raise NotImplementedError("only MCAR missingness in v1")
        self.D = int(fb_cfg["delay"])
        self._last_y = None
        self.kind = fb_cfg["noise"].get("kind", "none")
        self.param = float(fb_cfg["noise"].get("param", 0.0))
        self.rig = fb_cfg["noise"].get("rig", {})

    def _score(self, t, a, fail):
        ph = self.dyn.phase_at(t)
        return self.dyn.normalize(ph.realized_reward(a, fail)) + self.sigma * self.tr["eps_A"][t]

    def emit(self, t, a, fail):
        tr = self.tr
        fail = int(fail)
        r_norm = self.dyn.normalize(self.dyn.phase_at(t).realized_reward(a, fail))
        y = self._score(t, a, fail)
        b = fail ^ int(tr["u_err_B"][t] < self.e_B)
        corrupted, ctype, conflict, faulty = False, "none", False, "none"

        if tr["u_corrupt"][t] < self.eta:
            corrupted = True
            if self.noise_model == "mixed":
                ctype = CORRUPTION_TYPES[int(tr["corrupt_type"][t])]
                if ctype == "stuck" and self._last_y is None:
                    ctype = "replace"
            elif self.noise_model == "symmetric_flip":
                # Zero-information control: BOTH channels replaced with independent draws
                # unrelated to ground truth. Neither v_range nor v_agree has real signal to
                # detect here -- distinct from "correlated", where both channels are wrong
                # but still consistent with each other (undetectable by redundancy specifically).
                ctype = "symmetric_flip"
                y = float(tr["u_replace"][t])
                b = int(tr["spike_sign"][t])
            elif self.noise_model == "correlated":
                ctype = "correlated_flip"
                b = 1 - b
            elif self.noise_model == "independent_both":
                # Middle case: both channels corrupted, but
                # INDEPENDENTLY of each other (unlike "correlated", which keeps them
                # consistent). Each channel's own corruption draw is independent.
                ctype = "independent_both"
            elif self.noise_model == "mixed_hard":
                # Harder suite for the circularity test: none of these are
                # matched to the detector's exact thresholds. (i) in-range shift -- wrong but
                # stays inside the valid range, so v_range cannot catch it by construction;
                # (ii) jitter-stuck -- near-repeat with small noise, so exact-equality liveness
                # cannot catch it; (iii) channel-B independent -- B is wrong on its own while A
                # stays clean, testing whether agreement produces false positives on genuinely
                # good A events; (iv) replace, reused from the standard suite for continuity.
                ctype = ["inrange_shift", "jitter_stuck", "channelB_indep", "replace"][int(tr["corrupt_type"][t])]
            elif self.noise_model == "kind":
                # E3: a single named corruption kind at a chosen severity (feedback.noise.kind / .param)
                ctype = self.kind
            elif self.noise_model in ("targeted", "targeted_A"):
                # R1#2 adaptive (action-aware) adversary: sees the executed action and the true best action and,
                # within budget eta, makes the best action look like a failure and wrong actions look like successes.
                # "targeted": both channels flipped consistently (passes every check); "targeted_A": channel A only.
                ph = self.dyn.phase_at(t); orc = int(ph.oracle(int(tr["context"][t])))
                if (a == orc and not fail) or (a != orc and fail):
                    ctype = "correlated_flip" if self.noise_model == "targeted" else "flip"
                    if self.noise_model == "targeted":
                        b = 1 - b
                else:
                    corrupted, ctype = False, "none"
            elif self.noise_model == "rig_fault":
                # E3: Helwig-et-al-style sensor faults on channel A (offset, drift, noise, signal peak),
                # magnitudes given in feedback.noise.rig (derived from the calibration pool by scripts/e3_rigparams.py)
                ctype = ["rig_offset", "rig_drift", "rig_noise", "rig_peak"][int(tr["corrupt_type"][t])]
            else:
                raise ValueError(self.noise_model)
            if ctype in ("flip", "correlated_flip"):
                y = self._score(t, a, 1 - fail)
            elif ctype == "spike":
                mag = 1.5 + tr["u_spike"][t]
                y = mag if tr["spike_sign"][t] else -mag
            elif ctype == "stuck":
                y = self._last_y
            elif ctype == "replace":
                y = float(tr["u_replace"][t])
            elif ctype == "inrange_shift":
                true_score = self._score(t, a, fail)
                shift = 0.4 if tr["spike_sign"][t] else -0.4
                y = float(max(-0.2, min(1.2, true_score + shift)))
            elif ctype == "jitter_stuck":
                base = self._last_y if self._last_y is not None else y
                y = float(base + 0.01 * (2 * tr["u_spike"][t] - 1))
            elif ctype == "channelB_indep":
                b = 1 - b
            elif ctype == "add_spike":     # additive spike of +-param on the true score (mostly inside the valid range)
                y = float(self._score(t, a, fail) + (self.param if tr["spike_sign"][t] else -self.param))
            elif ctype == "stuck_jitter":  # repeat of the last value with jitter of std ~param (0 = exact stuck)
                base = self._last_y if self._last_y is not None else y
                y = float(base + self.param * math.sqrt(3) * (2 * tr["u_spike"][t] - 1))
            elif ctype == "shift":         # in-range shift of +-param, clipped to the valid range
                y = float(max(-0.2, min(1.2, self._score(t, a, fail) + (self.param if tr["spike_sign"][t] else -self.param))))
            elif ctype == "rig_offset":
                y = float(self._score(t, a, fail) + (self.rig["offset"] if tr["spike_sign"][t] else -self.rig["offset"]))
            elif ctype == "rig_drift":     # ramp: fraction of the maximum drift reached
                y = float(self._score(t, a, fail) + self.rig["drift"] * tr["u_spike"][t] * (1 if tr["spike_sign"][t] else -1))
            elif ctype == "rig_noise":
                y = float(self._score(t, a, fail) + self.rig["noise"] * tr["eps_A"][(t * 7 + 3) % len(tr["eps_A"])])
            elif ctype == "rig_peak":
                y = float(self._score(t, a, fail) + (self.rig["peak"] if tr["spike_sign"][t] else -self.rig["peak"]))
            elif ctype == "independent_both":
                if tr["u_spike"][t] < 0.5:
                    y = float(tr["u_replace"][t])
                if tr["spike_sign"][t]:
                    b = 1 - b

        if tr["u_conflict"][t] < self.q:
            conflict = True
            if int(tr["conflict_channel"][t]) == 0:
                faulty = "A"
                y = self._score(t, a, 1 - fail)
                corrupted = True
                ctype = "conflict_A" if ctype == "none" else ctype + "+conflict_A"
            else:
                faulty = "B"
                b = 1 - b

        self._last_y = float(y)
        d = sample_delay(self.D, tr["u_delay"][t])
        return FeedbackEvent(
            origin_t=t, delay=d, arrival_t=t + d, missing=bool(tr["u_missing"][t] < self.m),
            y_A=float(y), b=int(b), fail_true=fail, r_norm_true=float(r_norm),
            corrupted_A=corrupted, corruption_type=ctype, conflict=conflict, faulty_channel=faulty)
