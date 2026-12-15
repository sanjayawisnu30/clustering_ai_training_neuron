"""Fitur dan target.

Harga Bitcoin tidak stasioner (naik berkali-kali lipat), jadi model dilatih pada log-return.
Target: log-return kumulatif dari hari t ke t+h untuk h = 1..horizon. Harga diperoleh kembali
dengan ``Close(t+h) = Close(t) * exp(prediksi)``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from btclstm.config import FEATURES


def build_features(prices: pd.DataFrame) -> pd.DataFrame:
    """Fitur harian dari informasi sampai hari ini. Baris pertama NaN (hasil ``diff``)."""
    close = prices["Close"]
    return pd.DataFrame(
        {
            "ret": np.log(close).diff(),  # log-return Close
            "range": (prices["High"] - prices["Low"]) / close,  # volatilitas intraday
            "body": (close - prices["Open"]) / prices["Open"],  # arah dan besar candle
            "vol_chg": np.log1p(prices["Volume"]).diff(),  # perubahan volume
        },
        index=prices.index,
    )[list(FEATURES)]


def make_targets(close: np.ndarray, horizon: int) -> np.ndarray:
    """Log-return kumulatif ke depan ``(n, horizon)``; ``NaN`` di ekor yang belum lengkap."""
    if horizon < 1:
        raise ValueError("horizon minimal 1")
    log_close = np.log(np.asarray(close, dtype=float))
    n = len(log_close)
    targets = np.full((n, horizon), np.nan)
    for h in range(1, horizon + 1):
        targets[: n - h, h - 1] = log_close[h:] - log_close[: n - h]
    return targets
