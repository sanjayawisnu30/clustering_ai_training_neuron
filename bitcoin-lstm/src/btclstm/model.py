"""Model LSTM kuantil: pinball loss, pembangunan, pelatihan, dan prediksi.

Satu model memprediksi ``horizon x n_kuantil`` angka: kuantil log-return kumulatif untuk tiap
horizon. Modul ini satu-satunya (bersama ``forecast`` dan ``pipeline``) yang memakai TensorFlow.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import keras
import numpy as np
from keras import layers
from sklearn.preprocessing import StandardScaler

from btclstm.config import HyperParams, ModelConfig
from btclstm.dataset import Fold


@keras.saving.register_keras_serializable(package="btclstm")
class PinballLoss(keras.losses.Loss):
    """Pinball (quantile) loss. ``y_true``: (B, H); ``y_pred``: (B, H*Q) -> (B, H, Q)."""

    def __init__(
        self, quantiles: Sequence[float], horizon: int, name: str = "pinball", **kwargs
    ) -> None:
        super().__init__(name=name, **kwargs)
        self.quantiles = [float(q) for q in quantiles]
        self.horizon = int(horizon)

    def call(self, y_true, y_pred):
        ops = keras.ops
        q = ops.convert_to_tensor(self.quantiles, dtype="float32")
        y_pred = ops.reshape(y_pred, (-1, self.horizon, len(self.quantiles)))
        err = ops.expand_dims(ops.cast(y_true, "float32"), -1) - y_pred
        return ops.mean(ops.maximum(q * err, (q - 1.0) * err), axis=(1, 2))

    def get_config(self) -> dict:
        config = super().get_config()
        config.update(quantiles=self.quantiles, horizon=self.horizon)
        return config


def build_quantile_model(params: HyperParams, n_features: int, cfg: ModelConfig) -> keras.Model:
    """LSTM bertumpuk lalu Dense ``horizon * n_kuantil``, dikompilasi dengan pinball loss."""
    model = keras.Sequential([layers.Input(shape=(params.time_steps, n_features))])
    for k in range(params.n_layers):
        model.add(layers.LSTM(params.units, return_sequences=k < params.n_layers - 1))
        model.add(layers.Dropout(params.dropout))
    model.add(layers.Dense(cfg.horizon * cfg.n_quantiles))
    model.compile(
        optimizer=keras.optimizers.Adam(params.lr, clipnorm=1.0),
        loss=PinballLoss(cfg.quantiles, cfg.horizon),
    )
    return model


def fit_fold(fold: Fold, params: HyperParams, seed: int, cfg: ModelConfig) -> keras.Model:
    """Latih satu model pada fold dengan early stopping pada validation loss."""
    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)
    model = build_quantile_model(params, fold.x_tr.shape[2], cfg)
    model.fit(
        fold.x_tr,
        fold.y_tr,
        validation_data=(fold.x_va, fold.y_va),
        epochs=cfg.max_epochs,
        batch_size=params.batch_size,
        shuffle=True,
        verbose=0,
        callbacks=[
            keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=cfg.patience, restore_best_weights=True
            )
        ],
    )
    return model


def predict_quantiles(
    model: keras.Model, x: np.ndarray, scaler_y: StandardScaler, cfg: ModelConfig
) -> np.ndarray:
    """Kuantil log-return kumulatif ``(N, horizon, n_kuantil)``, satuan return asli, terurut."""
    q = model.predict(x, batch_size=512, verbose=0).reshape(-1, cfg.horizon, cfg.n_quantiles)
    q = q * scaler_y.scale_[None, :, None] + scaler_y.mean_[None, :, None]
    return np.sort(q, axis=-1)


def save_model(model: keras.Model, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save(path)


def load_model(path: Path) -> keras.Model:
    """Muat model untuk inferensi (tanpa optimizer/loss)."""
    return keras.models.load_model(path, compile=False)
