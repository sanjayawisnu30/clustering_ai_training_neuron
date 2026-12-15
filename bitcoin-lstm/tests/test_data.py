"""Uji pemuatan dan pembersihan data."""

from __future__ import annotations

import sys
import types

import numpy as np
import pandas as pd
import pytest

from btclstm import data
from btclstm.config import REQUIRED_COLUMNS, Paths


def test_loads_yfinance_format_with_extra_header_rows(dataset_root: Paths, prices) -> None:
    df = data.load_prices(dataset_root)
    assert list(df.columns) == list(REQUIRED_COLUMNS)
    assert len(df) == len(prices)
    assert df["Date"].is_monotonic_increasing
    assert df["Close"].dtype == float


def test_clean_format_is_accepted_too(prices) -> None:
    df = data.clean_prices(prices)
    pd.testing.assert_frame_equal(df, prices, check_dtype=False)


def test_duplicate_dates_keep_last_and_order_is_sorted(prices) -> None:
    shuffled = pd.concat([prices.iloc[::-1], prices.iloc[[10]].assign(Close=999.0)])
    df = data.clean_prices(shuffled)
    assert len(df) == len(prices)
    assert df["Date"].is_monotonic_increasing
    assert df.loc[df["Date"] == prices.loc[10, "Date"], "Close"].iloc[0] == 999.0


def test_missing_columns_raise(prices) -> None:
    with pytest.raises(ValueError, match="kolom wajib"):
        data.clean_prices(prices.drop(columns="Volume"))


def test_too_few_rows_raise(prices) -> None:
    with pytest.raises(ValueError, match="terlalu sedikit"):
        data.clean_prices(prices.head(20))


def test_non_positive_prices_raise(prices) -> None:
    bad = prices.copy()
    bad.loc[5, "Close"] = 0.0
    with pytest.raises(ValueError, match="harga <= 0"):
        data.clean_prices(bad)


def test_missing_file_has_helpful_message(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match=r"bitcoin_historical\.csv"):
        data.load_prices(Paths(root=tmp_path))


def test_from_yfinance_flattens_multiindex_columns(prices) -> None:
    frame = prices.set_index("Date")
    frame.columns = pd.MultiIndex.from_product([frame.columns, ["BTC-USD"]])
    raw = data._from_yfinance(frame)
    assert list(raw.columns) == list(REQUIRED_COLUMNS)


def test_update_csv_appends_new_rows(
    dataset_root: Paths, prices, monkeypatch: pytest.MonkeyPatch
) -> None:
    last = prices["Date"].max()
    new_dates = pd.date_range(last, periods=4, freq="D")  # hari terakhir dikoreksi + 3 baru
    fresh = pd.DataFrame(
        {
            "Open": 1.0,
            "High": 2.0,
            "Low": 0.5,
            "Close": np.linspace(1, 1.3, 4),
            "Volume": 10.0,
        },
        index=pd.Index(new_dates, name="Date"),
    )
    fake = types.SimpleNamespace(download=lambda *_args, **_kwargs: fresh)
    monkeypatch.setitem(sys.modules, "yfinance", fake)
    merged = data.update_csv(dataset_root)
    assert len(merged) == len(prices) + 3
    assert merged["Date"].max() == new_dates[-1]
    assert data.load_prices(dataset_root)["Date"].max() == new_dates[-1]
