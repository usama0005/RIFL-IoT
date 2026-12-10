"""Constant clock-offset estimate. Believed origin = true origin + k. For each candidate k, measure how much of
the reward variance is explained by the action executed at (tag - k); the right k explains the most. Model-free: uses
only the agent's own action log and received rewards."""
from collections import deque

import numpy as np


class OffsetEstimator:
    def __init__(self, max_offset=8, window=200, min_events=40, margin=0.05):
        self.max_offset, self.min_events, self.margin = int(max_offset), int(min_events), float(margin)
        self.buf = deque(maxlen=int(window))
        self.actions = {}          # t -> executed action (never popped)
        self.k = 0

    def record_action(self, t, a):
        self.actions[t] = int(a)

    def add(self, tag, y):
        self.buf.append((int(tag), float(min(max(y, 0.0), 1.0))))

    def explained(self, k):
        pairs = [(self.actions[t - k], y) for t, y in self.buf if (t - k) in self.actions]
        if len(pairs) < self.min_events:
            return None
        a = np.array([p[0] for p in pairs]); y = np.array([p[1] for p in pairs])
        tot = ((y - y.mean()) ** 2).sum()
        if tot <= 0:
            return 0.0
        within = sum(((y[a == u] - y[a == u].mean()) ** 2).sum() for u in np.unique(a))
        return float(1.0 - within / tot)

    def estimate(self):
        scores = {k: self.explained(k) for k in range(-self.max_offset, self.max_offset + 1)}
        scores = {k: v for k, v in scores.items() if v is not None}
        if not scores:
            return self.k
        best = max(scores, key=scores.get)
        if scores[best] > scores.get(self.k, -1.0) + self.margin:     # hysteresis against noise
            self.k = best
        return self.k
