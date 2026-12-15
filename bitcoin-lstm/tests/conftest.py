"""Fixture bersama: deret harga sintetis (random walk dengan volatilitas bergerombol)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from btclstm.config import HyperParams, ModelConfig, Paths

N_DAYS = 700


def make_prices(n: int = N_DAYS, seed: int = 3) -> pd.DataFrame:
    """Harga harian sintetis dengan kolom yang sama seperti data asli."""
    rng = np.random.default_rng(seed)
    vol = 0.02 + 0.015 * np.abs(np.sin(np.arange(n) / 40))
    ret = rng.normal(0.0005, vol)
    close = 100 * np.exp(np.cumsum(ret))
    open_ = np.r_[close[0], close[:-1]] * np.exp(rng.normal(0, 0.003, n))
    high = np.maximum(open_, close) * np.exp(np.abs(rng.normal(0, 0.008, n)))
    low = np.minimum(open_, close) * np.exp(-np.abs(rng.normal(0, 0.008, n)))
    return pd.DataFrame(
        {
            "Date": pd.date_range("2020-01-01", periods=n, freq="D"),
            "Open": open_,
            "High": high,
            "Low": low,
            "Close": close,
            "Volume": rng.integers(1_000, 50_000, n).astype(float),
        }
    )


@pytest.fixture(scope="session")
def prices() -> pd.DataFrame:
    return make_prices()


@pytest.fixture(scope="session")
def tiny_cfg() -> ModelConfig:
    """Konfigurasi kecil agar uji yang melatih model selesai dalam hitungan detik."""
    return ModelConfig(
        horizon=3,
        n_folds=2,
        n_tune_folds=1,
        max_epochs=2,
        patience=1,
        n_seeds_wf=1,
        n_seeds_final=2,
        n_trials=2,
    )


@pytest.fixture(scope="session")
def tiny_params() -> HyperParams:
    return HyperParams(time_steps=10, n_layers=1, units=8, dropout=0.1, lr=1e-2, batch_size=64)


@pytest.fixture(scope="session")
def report(prices: pd.DataFrame, tiny_cfg: ModelConfig, tiny_params: HyperParams):
    """Laporan lengkap hasil pelatihan kecil (dipakai bersama oleh banyak uji)."""
    from btclstm.pipeline import build_report

    return build_report(prices, tiny_params, tiny_cfg)


@pytest.fixture
def dataset_root(prices: pd.DataFrame, tmp_path: Path) -> Paths:
    """Folder proyek sementara berisi CSV sintetis dalam format yfinance (3 baris header)."""
    paths = Paths(root=tmp_path)
    paths.dataset_dir.mkdir(parents=True)
    columns = ["Price", "Close", "High", "Low", "Open", "Volume"]
    body = prices.assign(Date=prices["Date"].dt.strftime("%Y-%m-%d"))
    body = body.rename(columns={"Date": "Price"})[columns]
    header = pd.DataFrame(
        [
            ["Ticker", "BTC-USD", "BTC-USD", "BTC-USD", "BTC-USD", "BTC-USD"],
            ["Date", None, None, None, None, None],
        ],
        columns=columns,
    )
    pd.concat([header, body]).to_csv(paths.prices_csv, index=False)
    return paths
