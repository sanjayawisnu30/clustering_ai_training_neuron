"""Eksplorasi data (EDA): kualitas data, statistik return, volatilitas, autokorelasi.

Semua fungsi murni pandas/numpy (tanpa TensorFlow) sehingga ringan dipakai dashboard.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from btclstm.config import PRICE_COLUMNS


def log_returns(prices: pd.DataFrame) -> pd.Series:
    """Log-return harian Close (indeks mengikuti ``prices``; baris pertama NaN)."""
    return np.log(prices["Close"]).diff()


def quality_report(prices: pd.DataFrame) -> pd.Series:
    """Pengecekan kualitas data: kosong, duplikat, gap harian, OHLC tidak konsisten, dst."""
    full_range = pd.date_range(prices["Date"].min(), prices["Date"].max(), freq="D")
    gaps = full_range.difference(pd.DatetimeIndex(prices["Date"]))
    open_close = prices[["Open", "Close"]]
    bad_ohlc = (
        (prices["High"] < prices["Low"])
        | open_close.lt(prices["Low"], axis=0).any(axis=1)
        | open_close.gt(prices["High"], axis=0).any(axis=1)
    )
    return pd.Series(
        {
            "Jumlah baris": len(prices),
            "Tanggal awal": prices["Date"].min().date(),
            "Tanggal akhir": prices["Date"].max().date(),
            "Nilai kosong (total)": int(prices.isna().sum().sum()),
            "Tanggal duplikat": int(prices["Date"].duplicated().sum()),
            "Tanggal hilang (gap harian)": len(gaps),
            "Baris OHLC tidak konsisten": int(bad_ohlc.sum()),
            "Harga <= 0": int((prices[list(PRICE_COLUMNS)] <= 0).sum().sum()),
            "Volume = 0": int((prices["Volume"] == 0).sum()),
        },
        name="Hasil pengecekan",
    )


def return_stats(prices: pd.DataFrame) -> pd.Series:
    """Statistik log-return harian, termasuk skewness dan kurtosis (ekor tebal)."""
    ret = log_returns(prices).dropna()
    return pd.Series(
        {
            "Rata-rata": ret.mean(),
            "Std": ret.std(),
            "Min": ret.min(),
            "Max": ret.max(),
            "Skewness": ret.skew(),
            "Kurtosis (excess)": ret.kurt(),
        },
        name="Log-return harian",
    )


def extreme_days(prices: pd.DataFrame, n: int = 5) -> pd.DataFrame:
    """``n`` hari dengan kenaikan dan ``n`` hari dengan penurunan terbesar."""
    ret = log_returns(prices).dropna()
    top, bottom = ret.nlargest(n), ret.nsmallest(n)
    frames = [
        prices.loc[part.index, ["Date", "Close"]].assign(Return=part, Jenis=label)
        for part, label in ((top, "Naik"), (bottom, "Turun"))
    ]
    return pd.concat(frames, ignore_index=True)[["Jenis", "Date", "Close", "Return"]]


def trend_volatility(
    prices: pd.DataFrame, ma_windows: tuple[int, ...] = (50, 200), vol_window: int = 30
) -> pd.DataFrame:
    """Close, moving average, dan standar deviasi bergulir dari log-return."""
    frame = pd.DataFrame({"Date": prices["Date"], "Close": prices["Close"]})
    for window in ma_windows:
        frame[f"MA {window}"] = prices["Close"].rolling(window).mean()
    frame[f"Volatilitas {vol_window}h"] = log_returns(prices).rolling(vol_window).std()
    return frame


def autocorrelation(prices: pd.DataFrame, max_lag: int = 30) -> pd.DataFrame:
    """Autokorelasi per lag untuk harga, log-return, dan |log-return|.

    Harga hampir selalu sangat berkorelasi dengan kemarin; return hampir tidak. Autokorelasi
    |return| menunjukkan adanya pola pada besarnya perubahan (volatility clustering).
    """
    ret = log_returns(prices).dropna()
    lags = range(1, max_lag + 1)
    return pd.DataFrame(
        {
            "lag": list(lags),
            "Harga Close": [prices["Close"].autocorr(lag) for lag in lags],
            "Log-return": [ret.autocorr(lag) for lag in lags],
            "|Log-return|": [ret.abs().autocorr(lag) for lag in lags],
        }
    )


def ohlcv_correlation(prices: pd.DataFrame) -> pd.DataFrame:
    """Korelasi antar kolom harga dan volume."""
    return prices[["Open", "High", "Low", "Close", "Volume"]].corr()
