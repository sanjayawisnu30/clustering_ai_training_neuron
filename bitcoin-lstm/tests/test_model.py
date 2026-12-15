"""Uji model LSTM kuantil (melatih model kecil)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from btclstm.config import HyperParams, ModelConfig
from btclstm.dataset import SeriesData
from btclstm.model import (
    PinballLoss,
    build_quantile_model,
    fit_fold,
    load_model,
    predict_quantiles,
    save_model,
)


@pytest.fixture(scope="module")
def fold_and_data(prices, tiny_cfg):
    series = SeriesData(prices, tiny_cfg)
    seg = series.segments()[0]
    return series, series.make_fold(seg.start, seg.end, 10)


def test_pinball_loss_matches_numpy() -> None:
    quantiles = [0.1, 0.5, 0.9]
    loss = PinballLoss(quantiles, horizon=2)
    rng = np.random.default_rng(0)
    y_true = rng.normal(size=(5, 2)).astype("float32")
    y_pred = rng.normal(size=(5, 2 * 3)).astype("float32")
    err = y_true[..., None] - y_pred.reshape(5, 2, 3)
    q = np.array(quantiles)
    expected = np.maximum(q * err, (q - 1) * err).mean()
    assert float(loss(y_true, y_pred)) == pytest.approx(expected, rel=1e-5)


def test_loss_config_roundtrip() -> None:
    loss = PinballLoss([0.05, 0.5, 0.95], horizon=4)
    clone = PinballLoss.from_config(loss.get_config())
    assert clone.quantiles == loss.quantiles
    assert clone.horizon == 4


def test_model_outputs_horizon_times_quantiles(tiny_cfg: ModelConfig, tiny_params: HyperParams):
    model = build_quantile_model(tiny_params, 4, tiny_cfg)
    assert model.output_shape == (None, tiny_cfg.horizon * tiny_cfg.n_quantiles)


def test_fit_and_predict_returns_sorted_quantiles(fold_and_data, tiny_cfg, tiny_params) -> None:
    _, fold = fold_and_data
    model = fit_fold(fold, tiny_params, seed=1, cfg=tiny_cfg)
    q = predict_quantiles(model, fold.x_te, fold.scaler_y, tiny_cfg)
    assert q.shape == (len(fold.te), tiny_cfg.horizon, tiny_cfg.n_quantiles)
    assert np.all(np.diff(q, axis=-1) >= 0)  # tidak saling menyilang
    assert np.isfinite(q).all()


def test_same_seed_gives_same_predictions(fold_and_data, tiny_cfg, tiny_params) -> None:
    _, fold = fold_and_data
    first = predict_quantiles(
        fit_fold(fold, tiny_params, 7, tiny_cfg), fold.x_te, fold.scaler_y, tiny_cfg
    )
    second = predict_quantiles(
        fit_fold(fold, tiny_params, 7, tiny_cfg), fold.x_te, fold.scaler_y, tiny_cfg
    )
    np.testing.assert_allclose(first, second, rtol=1e-4, atol=1e-5)


def test_save_and_load_roundtrip(fold_and_data, tiny_cfg, tiny_params, tmp_path: Path) -> None:
    _, fold = fold_and_data
    model = fit_fold(fold, tiny_params, 3, tiny_cfg)
    save_model(model, tmp_path / "m.keras")
    loaded = load_model(tmp_path / "m.keras")
    np.testing.assert_allclose(
        model.predict(fold.x_te, verbose=0), loaded.predict(fold.x_te, verbose=0), atol=1e-5
    )
