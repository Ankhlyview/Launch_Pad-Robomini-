"""Least-squares / EKF estimator tests (no ROS required)."""

import math

import numpy as np
import pytest

from robomini_vision.fitting_of_buff import Fitting
from robomini_vision.myEKF import EKFofBuff


def _fill_window(fit, times, thetas):
    fit.window_time.clear()
    fit.window_theta.clear()
    for t, th in zip(times, thetas):
        fit.window_time.append(float(t))
        fit.window_theta.append(float(th))


def test_least_squares_prediction():
    fit = Fitting(None, mode=0, min_length=5, length=50)
    times = np.linspace(0.0, 0.5, 20)
    thetas = 0.3 + 0.8 * times
    _fill_window(fit, times, thetas)
    pred = fit.Omega(0.1)
    assert pred == pytest.approx(0.3 + 0.8 * 0.6, abs=1e-6)


def test_ekf_requires_one_second_then_initialises():
    fit = Fitting(None, mode=1, min_length=5, length=100,
                  init_seconds=1.0)
    a, w, lam = 0.9, 1.95, 0.3
    # reference motion model: theta(t) = theta0 + (K0-a)t + (a/w)(cos(l)-cos(wt+l))
    theta0 = 0.2
    times = np.arange(0.0, 0.91, 0.05)
    thetas = theta0 + (2.09 - a) * times + (a / w) * (
        math.cos(lam) - np.cos(w * times + lam))
    _fill_window(fit, times, thetas)
    fit.now = 0.9
    fit.first_seen = 0.0
    assert fit.try_init_ekf() is False
    assert fit.ekf_ready is False

    times = np.arange(0.0, 1.11, 0.05)
    thetas = theta0 + (2.09 - a) * times + (a / w) * (
        math.cos(lam) - np.cos(w * times + lam))
    _fill_window(fit, times, thetas)
    fit.now = 1.1
    assert fit.try_init_ekf() is True
    assert fit.ekf_ready is True
    assert fit.X[1] == pytest.approx(a, abs=0.05)
    assert fit.X[2] == pytest.approx(w, abs=0.05)

    pred = fit.predict(0.05)
    assert pred is not None
    assert np.isfinite(pred)


def test_predict_empty_window_returns_none():
    fit = Fitting(None, mode=1, min_length=5, length=50, init_seconds=1.0)
    fit.ekf_ready = True
    assert fit.predict(0.1) is None

    fit.window_time.append(0.0)
    fit.window_theta.append(0.2)
    assert fit.predict(0.1) == pytest.approx(0.2)


def test_ekf_update_runs():
    ekf = EKFofBuff(R=1e-4, q=1e-8)
    X = np.array([0.0, 0.9, 1.95, 0.0], dtype=float)
    P = np.diag([1e-4, 1e-2, 2.5e-3, 1e-2])
    X, P = ekf.update(X, P, 0.1, 0.0, 0.05)
    assert X.shape == (4,)
    assert P.shape == (4, 4)
    assert np.all(np.linalg.eigvals(P) > -1e-12)


def test_big_rune_never_uses_static_mode(monkeypatch):
    from collections import deque

    fit = Fitting(None, mode=1, rune_mode="big", init_seconds=2.5)
    fit.ekf_ready = True
    fit.X = np.array([0.0, 1.0, 1.95, 0.0])
    fit.P = np.eye(4)
    fit.now = 1.0
    fit.window_theta = deque([0.0, 0.001, 0.002])
    fit.window_time = deque([0.0, 0.016, 0.032])
    called = []
    monkeypatch.setattr(fit, "run_ekf", lambda delta: called.append(delta) or 0.123)
    assert fit.predict(0.1) == pytest.approx(0.123)
    assert called == [0.1]
    assert fit.static_mode is False


def test_clip_a_w_updates_covariance():
    fit = Fitting(None, mode=1)
    fit.X = np.array([0.0, 1.2, 1.7, 0.0])
    fit.P = np.eye(4)
    assert fit._clip_ekf_state() is True
    assert fit.X[1] == pytest.approx(1.045)
    assert fit.X[2] == pytest.approx(1.884)
    assert fit.P[1, 0] == 0.0
    assert fit.P[2, 3] == 0.0
    assert fit.P[1, 1] > 0.0


def test_default_init_seconds_is_2_5_and_q_is_split():
    fit = Fitting(None, mode=1)
    assert fit.init_seconds == pytest.approx(2.5)
    assert fit.rune_mode == "big"
    q = np.diag(fit.EKF.Q)
    assert q[0] > q[1] > q[2]
