"""Uji fungsi EDA."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from btclstm import eda


def test_quality_report_flags_problems(prices) -> None:
    clean = eda.quality_report(prices)
    assert clean["Nilai kosong (total)"] == 0
    assert clean["Tanggal hilang (gap harian)"] == 0
    assert clean["Baris OHLC tidak konsisten"] == 0

    broken = prices.drop(index=[10, 11]).copy()
    broken.loc[20, "High"] = broken.loc[20, "Low"] * 0.5  # High < Low
    report = eda.quality_report(broken)
    assert report["Tanggal hilang (gap harian)"] == 2
    assert report["Baris OHLC tidak konsisten"] >= 1


def test_return_stats_and_extreme_days(prices) -> None:
    stats = eda.return_stats(prices)
    ret = eda.log_returns(prices).dropna()
    assert stats["Rata-rata"] == pytest.approx(ret.mean())
    assert stats["Max"] == pytest.approx(ret.max())
    extreme = eda.extreme_days(prices, n=3)
    assert len(extreme) == 6
    assert set(extreme["Jenis"]) == {"Naik", "Turun"}
    assert extreme.loc[extreme["Jenis"] == "Naik", "Return"].max() == pytest.approx(ret.max())
    assert extreme.loc[extreme["Jenis"] == "Turun", "Return"].min() == pytest.approx(ret.min())


def test_trend_volatility_columns_and_warmup(prices) -> None:
    frame = eda.trend_volatility(prices)
    assert {"MA 50", "MA 200", "Volatilitas 30h"} <= set(frame.columns)
    assert frame["MA 200"].iloc[:199].isna().all()
    assert frame["MA 200"].iloc[199] == pytest.approx(prices["Close"].iloc[:200].mean())


def test_price_is_far_more_autocorrelated_than_returns(prices) -> None:
    acf = eda.autocorrelation(prices, max_lag=10)
    assert list(acf["lag"]) == list(range(1, 11))
    assert acf.loc[0, "Harga Close"] > 0.9
    assert abs(acf.loc[0, "Log-return"]) < 0.2


def test_ohlcv_correlation_is_symmetric_with_unit_diagonal(prices) -> None:
    corr = eda.ohlcv_correlation(prices)
    assert corr.shape == (5, 5)
    assert np.allclose(np.diag(corr), 1)
    pd.testing.assert_frame_equal(corr, corr.T)
