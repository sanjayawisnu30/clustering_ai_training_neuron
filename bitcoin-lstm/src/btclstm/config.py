"""Konfigurasi terpusat: lokasi file, nama kolom, dan hyperparameter.

Semua "angka ajaib" ada di sini supaya mudah diubah dan diuji.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

# bitcoin-lstm/ (src/btclstm/config.py -> naik tiga tingkat)
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_FILE = "bitcoin_historical.csv"

PRICE_COLUMNS: tuple[str, ...] = ("Open", "High", "Low", "Close")
REQUIRED_COLUMNS: tuple[str, ...] = ("Date", "Open", "High", "Low", "Close", "Volume")

# Fitur yang dihitung dari informasi sampai hari ini (tanpa kebocoran dari masa depan).
FEATURES: tuple[str, ...] = ("ret", "range", "body", "vol_chg")

# Kuantil yang wajib ada: 5/95 = interval 90%, 25/75 = interval 50%, 50 = median.
REQUIRED_QUANTILES: tuple[float, ...] = (0.05, 0.25, 0.5, 0.75, 0.95)

# Data train+val minimal (sampel) sebelum fold pertama, supaya model punya bahan belajar.
MIN_TRAIN_SAMPLES = 150


@dataclass(frozen=True)
class Paths:
    """Lokasi file project."""

    root: Path = PROJECT_ROOT

    @property
    def dataset_dir(self) -> Path:
        return self.root / "dataset"

    @property
    def artifact_dir(self) -> Path:
        return self.root / "artifacts"

    @property
    def prices_csv(self) -> Path:
        return self.dataset_dir / DATASET_FILE

    @property
    def report_file(self) -> Path:
        return self.artifact_dir / "btc_report.pkl"

    @property
    def best_params_file(self) -> Path:
        return self.artifact_dir / "best_params.json"

    @property
    def trials_csv(self) -> Path:
        return self.artifact_dir / "tuning_trials.csv"

    @property
    def optuna_db(self) -> Path:
        return self.artifact_dir / "optuna_btc.db"

    @property
    def ensemble_dir(self) -> Path:
        return self.artifact_dir / "ensemble"


@dataclass(frozen=True)
class HyperParams:
    """Hyperparameter model LSTM (hasil tuning disimpan di ``best_params.json``)."""

    time_steps: int = 30
    n_layers: int = 2
    units: int = 64
    dropout: float = 0.2
    lr: float = 1e-3
    batch_size: int = 64

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HyperParams:
        known = {k: data[k] for k in cls.__dataclass_fields__ if k in data}
        return cls(**known)


@dataclass(frozen=True)
class ModelConfig:
    """Pengaturan evaluasi walk-forward, model kuantil, dan backtest."""

    horizon: int = 7  # prediksi 1..horizon hari ke depan
    quantiles: tuple[float, ...] = REQUIRED_QUANTILES
    dev_frac: float = 0.90  # 90% awal = dev (tuning + walk-forward), sisanya holdout
    n_folds: int = 5  # fold walk-forward (expanding window) di wilayah dev
    val_frac: float = 0.15  # bagian akhir train untuk early stopping
    fee: float = 0.001  # biaya transaksi per perubahan posisi (0,1%)
    max_epochs: int = 60
    patience: int = 8
    n_seeds_wf: int = 3  # seed per fold walk-forward
    n_seeds_final: int = 5  # seed untuk holdout dan ensemble akhir
    n_trials: int = 15  # trial Optuna
    n_tune_folds: int = 3  # fold terbaru yang dipakai untuk tuning
    seed: int = 42
    is_quick: bool = False  # True = dibangun dengan mode cepat (demo), bukan hasil akhir

    def __post_init__(self) -> None:
        missing = [q for q in REQUIRED_QUANTILES if q not in self.quantiles]
        if missing:
            raise ValueError(f"quantiles harus memuat {REQUIRED_QUANTILES}; kurang {missing}")
        if list(self.quantiles) != sorted(self.quantiles):
            raise ValueError("quantiles harus terurut naik")
        if self.horizon < 1:
            raise ValueError("horizon minimal 1")
        if not 0.5 <= self.dev_frac < 1:
            raise ValueError("dev_frac harus di antara 0,5 dan 1")
        if self.n_folds < 1 or self.n_tune_folds < 1 or self.n_tune_folds > self.n_folds:
            raise ValueError("n_tune_folds harus antara 1 dan n_folds")

    @property
    def embargo(self) -> int:
        """Jeda antar segmen: target multi-hari memakai harga sampai ``horizon`` hari ke depan."""
        return self.horizon

    @property
    def n_quantiles(self) -> int:
        return len(self.quantiles)

    def quick(self) -> ModelConfig:
        """Versi cepat (beberapa menit) untuk uji dan demo, bukan untuk hasil akhir."""
        return replace(
            self,
            max_epochs=4,
            patience=2,
            n_seeds_wf=1,
            n_seeds_final=2,
            n_trials=3,
            n_tune_folds=min(2, self.n_folds),
            is_quick=True,
        )

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ModelConfig:
        data = dict(data)
        if "quantiles" in data:
            data["quantiles"] = tuple(data["quantiles"])
        return cls(**data)
