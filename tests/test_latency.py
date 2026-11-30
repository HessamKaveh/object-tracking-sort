"""Latency study helpers: margin score, forecasting, box warping, conformal quantile (no data needed)."""
import numpy as np
import pytest

import latency_study as ls


def test_margin_score_zero_inside_and_scaled_by_height():
    pred = np.array([0.0, 0.0, 50.0, 100.0])
    assert ls.margin_score(pred, np.array([10.0, 10.0, 40.0, 90.0])) == 0.0
    assert ls.margin_score(pred, np.array([0.0, 0.0, 70.0, 100.0])) == pytest.approx(0.2)    # 20 px / 100 px
    assert ls.margin_score(pred, np.array([-30.0, -5.0, 50.0, 100.0])) == pytest.approx(0.3)


def test_forecast_constant_velocity():
    x = np.zeros(7); x[:4] = [100.0, 50.0, 2000.0, 0.5]; x[4] = 3.0
    b = ls.forecast(x, 2.0)
    assert (b[0] + b[2]) / 2 == pytest.approx(106.0)
    np.testing.assert_allclose(ls.forecast(x, 0.0), ls.x_to_box(x))


def test_warp_box_translation_and_zoom():
    A = np.array([[2.0, 0.0, 5.0], [0.0, 2.0, -1.0]])
    np.testing.assert_allclose(ls.warp_box(np.array([1.0, 2.0, 3.0, 4.0]), A), [7.0, 3.0, 11.0, 7.0])


def test_conformal_quantile_finite_sample_coverage():
    rng = np.random.default_rng(0)
    cal, test = rng.exponential(size=500), rng.exponential(size=20000)
    q = ls.conformal_quantile(cal, 0.1)
    assert 0.88 < (test <= q).mean() < 0.95
    assert ls.conformal_quantile(np.arange(9.0), 0.1) == 8.0          # ceil(10 * 0.9) / 9 -> max
    assert np.isnan(ls.conformal_quantile(np.array([]), 0.1))


def test_cumulative_cmc_composes_frame_to_frame(monkeypatch):
    step = np.array([[1.0, 0.0, 2.0], [0.0, 1.0, 0.0]])
    monkeypatch.setattr(ls.cmc, "load", lambda seq: {(f, 1): step for f in range(2, 6)})
    M = ls.cumulative_cmc("X", list(range(1, 6)))
    A = (M[5] @ np.linalg.inv(M[2]))[:2]
    np.testing.assert_allclose(A, [[1, 0, 6.0], [0, 1, 0]])            # three steps of +2 px
