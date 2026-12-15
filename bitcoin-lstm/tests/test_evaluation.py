"""Uji metrik probabilistik dan backtest."""

from __future__ import annotations

import numpy as np
import pytest

from btclstm.config import REQUIRED_QUANTILES
from btclstm.evaluation import backtest, evaluate_q, pinball_np, prob_up

Q = REQUIRED_QUANTILES


def test_pinball_matches_hand_calculation() -> None:
    y = np.array([[1.0]])
    q_pred = np.zeros((1, 1, len(Q)))
    # error = 1: tiap kuantil q memberi loss q * 1
    assert pinball_np(y, q_pred, Q)[0] == pytest.approx(np.mean(Q))


def _data(n: int = 400, h: int = 3):
    rng = np.random.default_rng(0)
    y = rng.normal(0, 0.02, (n, h))
    y_train = rng.normal(0, 0.02, (n, h))
    close0 = np.full(n, 100.0)
    return y, y_train, close0


def test_perfect_forecast_beats_historical_baseline() -> None:
    y, y_train, close0 = _data()
    perfect = np.repeat(y[..., None], len(Q), axis=-1)
    ev = evaluate_q(y, perfect, close0, y_train, Q)
    assert (ev["skill"] > 0.9).all()
    assert (ev["cov90"] == 1.0).all()
    assert (ev["mae_ratio"] < 0.01).all()
    assert (ev["dir_acc"] == 1.0).all()


def test_historical_quantiles_have_about_zero_skill_and_nominal_coverage() -> None:
    y, y_train, close0 = _data(n=4000)
    base = np.broadcast_to(np.quantile(y_train, Q, axis=0).T[None], (len(y), 3, len(Q)))
    ev = evaluate_q(y, base, close0, y_train, Q)
    assert ev["skill"].abs().max() < 0.02
    assert ev["cov90"].between(0.87, 0.93).all()
    assert ev["cov50"].between(0.47, 0.53).all()


def test_prob_up_is_monotone_in_location() -> None:
    base = np.quantile(np.random.default_rng(1).normal(0, 0.02, 5000), Q)
    shifts = np.array([-0.03, -0.01, 0.0, 0.01, 0.03])
    p = prob_up(base[None, :] + shifts[:, None], Q)
    assert np.all(np.diff(p) > 0)
    assert p[2] == pytest.approx(0.5, abs=0.05)
    assert ((p >= 0) & (p <= 1)).all()


def test_backtest_always_flat_keeps_capital() -> None:
    r = np.random.default_rng(2).normal(0, 0.02, 100)
    metrics, equity = backtest(np.zeros(100), r, fee=0.001)
    assert equity[-1] == pytest.approx(1.0)
    assert metrics["Jumlah transaksi"] == 0
    assert metrics["Di pasar (%)"] == 0


def test_backtest_buy_and_hold_pays_one_fee() -> None:
    r = np.full(10, 0.01)
    metrics, equity = backtest(np.ones(10), r, fee=0.001)
    assert equity[-1] == pytest.approx((1 + 0.01 - 0.001) * 1.01**9)
    assert metrics["Jumlah transaksi"] == 1
    assert metrics["Di pasar (%)"] == 100


def test_backtest_charges_fee_on_every_switch() -> None:
    pos = np.array([1, 0, 1, 0, 1, 0], dtype=float)
    metrics, equity = backtest(pos, np.zeros(6), fee=0.01)
    assert metrics["Jumlah transaksi"] == 6
    assert equity[-1] == pytest.approx(0.99**6)


def test_backtest_validates_lengths() -> None:
    with pytest.raises(ValueError):
        backtest(np.ones(3), np.ones(4), fee=0.0)
