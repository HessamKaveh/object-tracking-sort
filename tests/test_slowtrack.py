import numpy as np
import pytest

from slowtrack import MarginSchedule, SlowTracker, margin_score
from slowtrack import cmc


def test_margin_score():
    assert margin_score(np.array([0, 0, 10, 20.0]), np.array([0, 0, 10, 20.0])) == 0
    assert margin_score(np.array([0, 0, 10, 20.0]), np.array([-4, 0, 10, 22.0])) == pytest.approx(4 / 20)


def test_shipped_schedule_grows_with_staleness():
    for p in ("Kalman", "Kalman + ego"):
        s = MarginSchedule.shipped(p, 0.1)
        assert np.all(np.diff(s.q) >= -0.02)            # (almost) monotone in staleness
        assert s.margin(1.5) == np.inf                  # beyond the calibrated range: no guarantee
    assert MarginSchedule.shipped("Kalman + ego", 0.1).margin(0.6) < MarginSchedule.shipped("Kalman", 0.1).margin(0.6)


@pytest.mark.parametrize("scale", [0.3, 3.0])
def test_online_quantile_tracking_reaches_target(scale):
    """Scores far smaller or larger than the calibration: online margins still converge to 90 % coverage."""
    s = MarginSchedule([0, 1], [0.2], alpha=0.1, online=True, eta=0.05)
    rng = np.random.default_rng(0)
    miss = [s.feedback(0.5, scale * rng.exponential(0.1)) for _ in range(20000)]
    assert abs(np.mean(miss[5000:]) - 0.1) < 0.015
    off = MarginSchedule([0, 1], [0.2], alpha=0.1, online=False)
    miss_off = np.mean([off.feedback(0.5, scale * rng.exponential(0.1)) for _ in range(5000)])
    assert (miss_off > 0.3) if scale > 1 else (miss_off < 0.02)


def walker(t, v=60.0):
    x = 100 + v * t
    return np.array([[x, 200, x + 40, 300.0]])


def test_slow_tracker_life_cycle_and_forecast():
    rate, fps = 3.0, 30.0
    trk = SlowTracker(rate_hz=rate, cmc_on=False, online=False)
    img = np.zeros((480, 640, 3), np.uint8)
    for i in range(0, 60, 10):                                   # 3 Hz for 2 s
        out = trk.update(img, walker(i / fps), [0.9], t=i / fps)
    assert len(out) == 1                                         # confirmed after 0.1 s, not after 3 updates
    now = trk.where_now(50 / fps + 0.25)
    assert len(now) == 1
    true = walker(50 / fps + 0.25)[0]
    assert abs(now[0].box[0] - true[0]) < 4                     # constant-velocity forecast tracks the walker
    assert np.all(now[0].region[:2] <= true[:2]) and np.all(now[0].region[2:] >= true[2:])
    assert now[0].staleness == pytest.approx(0.25)


def test_feedback_from_own_detections():
    trk = SlowTracker(rate_hz=3, cmc_on=False, online=True)
    img = np.zeros((480, 640, 3), np.uint8)
    for i in range(0, 300, 10):
        t = i / 30
        trk.update(img, walker(t), [0.9], t=t)
        trk.where_now(t + 10 / 30)                              # forecast for the next detection's instant
    s = trk.schedules["Kalman"]
    assert s.n_feedback.sum() >= 25 and s.observed_coverage > 0.9


def test_cmc_recovers_camera_shift():
    rng = np.random.default_rng(0)
    base = (rng.random((240, 320)) * 255).astype(np.uint8)
    import cv2
    base = cv2.GaussianBlur(base, (5, 5), 0)
    A_true = np.array([[1, 0, 6.0], [0, 1, -4.0]])
    moved = cv2.warpAffine(base, A_true, (320, 240), borderMode=cv2.BORDER_REFLECT)
    A = cmc.estimate(base, moved, scale=1.0)
    np.testing.assert_allclose(A[:, 2], A_true[:, 2], atol=0.5)
