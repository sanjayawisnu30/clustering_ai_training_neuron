"""Evaluasi prediksi probabilistik multi-hari dan backtest strategi sederhana.

Murni numpy/pandas (tanpa TensorFlow), sehingga dipakai juga oleh dashboard.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

TRADING_DAYS = 365  # Bitcoin diperdagangkan setiap hari


def _levels(quantiles: Sequence[float]) -> np.ndarray:
    return np.asarray(quantiles, dtype=float)


def _index(quantiles: Sequence[float], level: float) -> int:
    levels = _levels(quantiles)
    return int(np.argmin(np.abs(levels - level)))


def pinball_np(y: np.ndarray, q_pred: np.ndarray, quantiles: Sequence[float]) -> np.ndarray:
    """Pinball loss per horizon. ``y``: (N, H); ``q_pred``: (N, H, Q)."""
    levels = _levels(quantiles)
    err = y[..., None] - q_pred
    return np.maximum(levels * err, (levels - 1) * err).mean(axis=(0, 2))


def evaluate_q(
    y: np.ndarray,
    q_pred: np.ndarray,
    close0: np.ndarray,
    y_train: np.ndarray,
    quantiles: Sequence[float],
) -> pd.DataFrame:
    """Metrik per horizon.

    - ``skill``: ``1 - pinball_model / pinball_baseline``; baseline = kuantil historis konstan
      dari return data train. Positif = lebih baik dari baseline.
    - ``cov90`` / ``cov50``: seberapa sering nilai aktual jatuh di interval 90% / 50%.
    - ``mae_ratio``: MAE harga prediksi median / MAE "harga tetap" (< 1 = lebih baik).
    - ``dir_acc``: ketepatan arah naik/turun dari prediksi median.
    """
    lo, hi = _index(quantiles, 0.05), _index(quantiles, 0.95)
    q25, q75 = _index(quantiles, 0.25), _index(quantiles, 0.75)
    mid = _index(quantiles, 0.5)
    base = np.broadcast_to(np.quantile(y_train, _levels(quantiles), axis=0).T[None], q_pred.shape)
    pb, pb0 = pinball_np(y, q_pred, quantiles), pinball_np(y, base, quantiles)
    median = q_pred[..., mid]
    price_true = close0[:, None] * np.exp(y)
    mae = np.abs(close0[:, None] * np.exp(median) - price_true).mean(0)
    mae_naive = np.abs(close0[:, None] - price_true).mean(0)
    return pd.DataFrame(
        {
            "pinball": pb,
            "pinball_base": pb0,
            "skill": 1 - pb / pb0,
            "cov90": ((y >= q_pred[..., lo]) & (y <= q_pred[..., hi])).mean(0),
            "cov50": ((y >= q_pred[..., q25]) & (y <= q_pred[..., q75])).mean(0),
            "width90_%": (np.exp(q_pred[..., hi]) - np.exp(q_pred[..., lo])).mean(0) * 100,
            "mae_ratio": mae / mae_naive,
            "dir_acc": (np.sign(median) == np.sign(y)).mean(0),
        },
        index=pd.RangeIndex(1, y.shape[1] + 1, name="horizon"),
    )


def prob_up(q1: np.ndarray, quantiles: Sequence[float]) -> np.ndarray:
    """P(return > 0) dari kuantil satu horizon ``(N, Q)`` lewat interpolasi CDF di titik 0."""
    levels = _levels(quantiles)
    cdf0 = np.array([np.interp(0.0, q, levels, left=0.02, right=0.98) for q in q1])
    return 1.0 - cdf0


def backtest(
    pos: np.ndarray, r_simple: np.ndarray, fee: float, *, label: str = ""
) -> tuple[dict[str, float], np.ndarray]:
    """Simulasi posisi harian (0 = tunai, 1 = beli) terhadap return sederhana hari berikutnya.

    Biaya ``fee`` dikenakan pada setiap perubahan posisi; posisi awal = tunai. Mengembalikan
    metrik dan kurva ekuitas (modal awal 1).
    """
    pos = np.asarray(pos, dtype=float)
    r_simple = np.asarray(r_simple, dtype=float)
    if len(pos) != len(r_simple) or len(pos) == 0:
        raise ValueError(f"panjang posisi dan return harus sama dan > 0 {label}".strip())
    turnover = np.abs(np.diff(np.r_[0.0, pos]))
    ret = pos * r_simple - fee * turnover
    equity = np.cumprod(1 + ret)
    years = len(ret) / TRADING_DAYS
    drawdown = equity / np.maximum.accumulate(equity) - 1
    std = ret.std()
    metrics = {
        "Total return (%)": (equity[-1] - 1) * 100,
        "CAGR (%)": (equity[-1] ** (1 / years) - 1) * 100,
        "Volatilitas (%)": std * np.sqrt(TRADING_DAYS) * 100,
        "Sharpe": ret.mean() / std * np.sqrt(TRADING_DAYS) if std > 0 else float("nan"),
        "Max drawdown (%)": drawdown.min() * 100,
        "Jumlah transaksi": int((turnover > 0).sum()),
        "Di pasar (%)": pos.mean() * 100,
    }
    return metrics, equity
