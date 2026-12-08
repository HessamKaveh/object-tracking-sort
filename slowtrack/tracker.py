"""SlowTracker: SORT/BYTE for perception loops that run well below camera rate, with
* a life cycle in seconds (confirm after 0.1 s, delete after 1 s), whatever the update rate;
* camera-motion compensation from the images themselves (no odometry needed);
* `where_now(t)`: a forecast of every person at time t plus a conformal safety margin that depends on how
  stale the information is, optionally repaired online from the tracker's own later detections.
"""
import math
from dataclasses import dataclass

import numpy as np

from . import cmc
from .margins import MarginSchedule, inflate, margin_score
from .sort import Tracker, x_to_box


@dataclass
class Track:
    id: int
    box: np.ndarray          # xyxy at the processed frame
    score: float


@dataclass
class NowPrediction:
    id: int
    box: np.ndarray          # forecast xyxy at the query time
    margin_px: float         # grow the box by this on every side (inf = outside the calibrated range)
    region: np.ndarray       # box inflated by margin_px
    staleness: float         # seconds since the processed frame this is based on


class SlowTracker:
    """
        trk = SlowTracker(rate_hz=3)
        trk.update(frame, boxes, scores, t=capture_time)       # each time the detector delivers
        for p in trk.where_now(t_now, frame=latest_image):      # at camera / control rate
            if overlaps(p.region, robot_zone): slow_down()
    """

    def __init__(self, rate_hz, confirm_s=0.1, delete_s=1.0, cmc_on=True, byte=True, alpha=0.1, online=True,
                 eta=0.03, schedule=None, match_tol_s=0.02, **tracker_kw):
        self.rate_hz, self.cmc_on = float(rate_hz), cmc_on
        self.tracker = Tracker(max_age=max(1, math.ceil(delete_s * rate_hz)),
                               min_hits=max(1, math.ceil(confirm_s * rate_hz)),
                               iou_thr=0.3, det_thr=0.5, low_thr=0.1, new_track_thr=0.6, byte=byte, **tracker_kw)
        self.schedules = {p: (schedule if schedule is not None else
                              MarginSchedule.shipped(p, alpha, online=online, eta=eta))
                          for p in ("Kalman + ego", "Kalman")}
        self.match_tol_s = match_tol_s
        self._last = None            # (time, grey image, boxes, {id: (state, box)})
        self._queries = []           # recent where_now outputs awaiting feedback: (t, predictor, {id: (box, stale)})
        self._dt = 1.0 / self.rate_hz

    # ------------------------------------------------------------------------------------------ tracking
    def update(self, frame, boxes, scores, t, feats=None):
        """frame: the image the detections come from (BGR or grey); t: its capture time (s)."""
        grey = cmc._grey(frame, 0.5) if self.cmc_on else None
        warp = None
        if self.cmc_on and self._last is not None:
            warp = cmc.estimate(self._last[1], grey, np.asarray(self._last[2]) * 0.5, scale=1.0)
            warp[:, 2] *= 2.0
        if self._last is not None and t > self._last[0]:
            self._dt = 0.8 * self._dt + 0.2 * (t - self._last[0])
        out = self.tracker.update(boxes, scores, warp=warp, feats=feats)
        states = {t_.id: t_.x.copy() for t_ in self.tracker.tracks if t_.time_since_update == 0}
        known = {int(r[4]): (states[int(r[4])], r[:4].copy()) for r in out if int(r[4]) in states}
        self._feedback(t, known)
        self._last = (t, grey, np.asarray(boxes, float).reshape(-1, 4), known)
        return [Track(int(r[4]), r[:4].copy(), float(r[5])) for r in out]

    # ------------------------------------------------------------------------------------- where is it now
    def where_now(self, t_now, frame=None, ego=None):
        """Forecast every confirmed track to time t_now. Ego-motion since the last processed frame comes from
        `ego` (2x3 transform, e.g. from odometry) or is estimated from `frame` (the newest camera image, which
        arrives without the detector's latency). Without either, the 'Kalman' schedule (wider) is used."""
        if self._last is None:
            return []
        t0, grey0, boxes0, known = self._last
        stale = max(0.0, t_now - t0)
        A = ego
        if A is None and frame is not None and self.cmc_on:
            A = cmc.estimate(grey0, cmc._grey(frame, 0.5), boxes0 * 0.5, scale=1.0)
            A[:, 2] *= 2.0
        pname = "Kalman" if A is None else "Kalman + ego"
        m_h = self.schedules[pname].margin(stale)
        steps = stale / self._dt
        res, record = [], {}
        for tid, (x, _) in known.items():
            y = x.copy(); y[:3] += steps * x[4:7]; y[2] = max(y[2], 1.0)
            box = x_to_box(y)
            if A is not None:
                p = np.array([[box[0], box[1]], [box[2], box[3]]]) @ np.asarray(A)[:, :2].T + np.asarray(A)[:, 2]
                box = np.r_[p.min(0), p.max(0)]
            m_px = m_h * (box[3] - box[1])
            res.append(NowPrediction(tid, box, m_px, inflate(box, m_px), stale))
            record[tid] = (box, stale)
        self._queries.append((t_now, pname, record))
        self._queries = [q for q in self._queries if t_now - q[0] <= 2.0]
        return res

    def _feedback(self, t, known):
        """A new detection at capture time t reveals where tracked people were at t: score the forecasts that
        were made for that same instant (same image coordinates) and steer the margins."""
        for tq, pname, record in self._queries:
            if abs(tq - t) <= self.match_tol_s:
                for tid, (box, stale) in record.items():
                    if tid in known:
                        self.schedules[pname].feedback(stale, margin_score(box, known[tid][1]))
        self._queries = [q for q in self._queries if q[0] > t + self.match_tol_s]
