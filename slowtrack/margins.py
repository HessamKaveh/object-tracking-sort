"""Conformal safety margins as a function of staleness, with optional online repair.

The margin of a forecast box is the smallest growth on every side, in units of the box height, that makes
it contain the true box (`margin_score`). A schedule holds one conformal quantile per staleness bin. With
`online=True` each bin's margin is then steered by quantile tracking (Angelopoulos, Barber & Bates, 2023):

    q_b <- max(0, q_b + eta * q_b(0) * (miss - alpha))

which keeps the long-run miss rate of every bin at alpha on any scene, with finite margins.
"""
import json
import os

import numpy as np

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def margin_score(pred, true):
    """Smallest inflation (in predicted-box heights) on every side so that `pred` contains `true` (xyxy)."""
    h = max(pred[3] - pred[1], 1.0)
    return max(0.0, pred[0] - true[0], true[2] - pred[2], pred[1] - true[1], true[3] - pred[3]) / h


def inflate(box, m_px):
    return np.array([box[0] - m_px, box[1] - m_px, box[2] + m_px, box[3] + m_px])


class MarginSchedule:
    def __init__(self, bins, q, alpha, online=False, eta=0.03, meta=None):
        self.bins = np.asarray(bins, float)          # staleness bin edges (s)
        self.q0 = np.asarray(q, float)               # offline quantiles (box heights)
        self.q = self.q0.copy()
        self.alpha, self.online, self.eta = alpha, online, eta
        self.meta = meta or {}
        self.n_feedback = np.zeros(len(self.q), int)
        self.n_miss = np.zeros(len(self.q), int)

    @classmethod
    def shipped(cls, predictor="Kalman + ego", alpha=0.1, **kw):
        with open(os.path.join(DATA, "margins_yolo11s_mot17.json")) as f:
            d = json.load(f)
        s = d["schedules"][predictor][str(alpha)]
        return cls(d["bins_s"], s, alpha, meta=dict(d["meta"], predictor=predictor), **kw)

    def bin(self, staleness):
        """Bin index, or -1 beyond the calibrated range (no guarantee there)."""
        if staleness < self.bins[0] or staleness > self.bins[-1]:
            return -1
        return int(min(np.searchsorted(self.bins, staleness, side="right") - 1, len(self.q) - 1))

    def margin(self, staleness):
        """Margin in box heights for this staleness; inf beyond the calibrated range (= stop / slow down)."""
        b = self.bin(staleness)
        return np.inf if b < 0 else float(self.q[b])

    def feedback(self, staleness, score):
        """Report the realised score of a forecast made at this staleness. Returns True if it was a miss."""
        b = self.bin(staleness)
        if b < 0:
            return False
        miss = score > self.q[b]
        self.n_feedback[b] += 1; self.n_miss[b] += int(miss)
        if self.online:
            self.q[b] = max(0.0, self.q[b] + self.eta * self.q0[b] * (float(miss) - self.alpha))
        return bool(miss)

    @property
    def observed_coverage(self):
        n = self.n_feedback.sum()
        return float(1 - self.n_miss.sum() / n) if n else float("nan")
