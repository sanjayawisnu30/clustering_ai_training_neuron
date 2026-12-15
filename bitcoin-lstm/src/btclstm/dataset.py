"""Pembagian data berurutan: segmen walk-forward, holdout, embargo, dan scaling per fold.

Prinsip anti-kebocoran:
- Pembagian selalu kronologis (tanpa shuffle).
- Antara train, validation, dan test ada jeda ``embargo`` hari, karena target multi-hari memakai
  harga sampai ``horizon`` hari ke depan.
- Scaler di-fit hanya dari data train fold tersebut.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from btclstm.config import FEATURES, MIN_TRAIN_SAMPLES, ModelConfig
from btclstm.features import build_features, make_targets


@dataclass(frozen=True)
class Segment:
    """Rentang indeks asal prediksi (inklusif) untuk satu fold test atau holdout."""

    name: str
    start: int
    end: int

    @property
    def size(self) -> int:
        return self.end - self.start + 1


@dataclass
class Fold:
    """Data siap latih untuk satu fold. Kolom ``*_te`` kosong pada fold akhir (tanpa test)."""

    time_steps: int
    tr: np.ndarray
    va: np.ndarray
    te: np.ndarray
    scaler_x: StandardScaler
    scaler_y: StandardScaler
    xs: np.ndarray  # fitur ter-scale untuk seluruh baris
    x_tr: np.ndarray
    y_tr: np.ndarray
    x_va: np.ndarray
    y_va: np.ndarray
    y_tr_raw: np.ndarray
    x_te: np.ndarray | None = None
    y_te: np.ndarray | None = None
    y_te_raw: np.ndarray | None = None
    close_te: np.ndarray | None = None
    dates_te: np.ndarray | None = None


class SeriesData:
    """Deret harga beserta fitur dan target, plus pembuat fold."""

    def __init__(self, prices: pd.DataFrame, cfg: ModelConfig) -> None:
        self.prices = prices.reset_index(drop=True)
        self.cfg = cfg
        self.n = len(self.prices)
        self.close = self.prices["Close"].to_numpy(dtype=float)
        self.dates = self.prices["Date"].to_numpy()
        self.features = build_features(self.prices)
        self.f_raw = self.features[list(FEATURES)].to_numpy(dtype=float)  # baris 0 = NaN
        self.targets = make_targets(self.close, cfg.horizon)
        self.last_valid = self.n - 1 - cfg.horizon  # sampel terakhir dengan target lengkap

    # ------------------------------------------------------------------ segmen
    @property
    def dev_n(self) -> int:
        return int(self.n * self.cfg.dev_frac)

    def segments(self) -> list[Segment]:
        """``n_folds`` fold walk-forward berurutan di wilayah dev, lalu holdout di akhir."""
        cfg = self.cfg
        length = int(self.n * (1 - cfg.dev_frac))
        if length < 1:
            raise ValueError("data terlalu pendek untuk membuat fold")
        segments = [
            Segment(
                f"WF{k + 1}",
                self.dev_n - (cfg.n_folds - k) * length,
                self.dev_n - (cfg.n_folds - k - 1) * length - 1,
            )
            for k in range(cfg.n_folds)
        ]
        if segments[0].start - cfg.embargo - 1 < MIN_TRAIN_SAMPLES:
            raise ValueError(
                f"data terlalu pendek: fold pertama hanya punya {segments[0].start} hari "
                f"sebelum periode test (butuh > {MIN_TRAIN_SAMPLES + cfg.embargo})"
            )
        segments.append(Segment("Holdout", self.dev_n, self.last_valid))
        return segments

    # ------------------------------------------------------------------ fold
    def make_split(
        self, test_start: int, test_end: int | None, time_steps: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Indeks sampel train, validation, dan test (dengan embargo) untuk satu fold."""
        cfg = self.cfg
        first = time_steps
        trval_end = test_start - cfg.embargo - 1
        n_trval = trval_end - first + 1
        if n_trval < MIN_TRAIN_SAMPLES:
            raise ValueError(
                f"data train terlalu sedikit ({n_trval} sampel) untuk time_steps={time_steps}"
            )
        n_tr = int(n_trval * (1 - cfg.val_frac))
        train = np.arange(first, first + n_tr)
        valid = np.arange(first + n_tr + cfg.embargo, trval_end + 1)
        if len(valid) < 1:
            raise ValueError("data validation kosong; kecilkan embargo atau val_frac")
        test = (
            np.arange(test_start, test_end + 1) if test_end is not None else np.array([], dtype=int)
        )
        return train, valid, test

    @staticmethod
    def _windows(xs: np.ndarray, rows: np.ndarray, time_steps: int) -> np.ndarray:
        return np.stack([xs[i - time_steps + 1 : i + 1] for i in rows]).astype("float32")

    def make_fold(self, test_start: int, test_end: int | None, time_steps: int) -> Fold:
        """Bangun fold; ``test_end=None`` berarti semua data dipakai untuk train dan validation."""
        train, valid, test = self.make_split(test_start, test_end, time_steps)
        scaler_x = StandardScaler().fit(self.f_raw[1 : train[-1] + 1])  # hanya data train
        scaler_y = StandardScaler().fit(self.targets[train])  # satu mean/std per horizon
        xs = np.nan_to_num(scaler_x.transform(self.f_raw))
        fold = Fold(
            time_steps=time_steps,
            tr=train,
            va=valid,
            te=test,
            scaler_x=scaler_x,
            scaler_y=scaler_y,
            xs=xs,
            x_tr=self._windows(xs, train, time_steps),
            y_tr=scaler_y.transform(self.targets[train]).astype("float32"),
            x_va=self._windows(xs, valid, time_steps),
            y_va=scaler_y.transform(self.targets[valid]).astype("float32"),
            y_tr_raw=self.targets[train],
        )
        if len(test):
            fold.x_te = self._windows(xs, test, time_steps)
            fold.y_te = scaler_y.transform(self.targets[test]).astype("float32")
            fold.y_te_raw = self.targets[test]
            fold.close_te = self.close[test]
            fold.dates_te = self.dates[test]
        return fold

    def make_final_fold(self, time_steps: int) -> Fold:
        """Fold tanpa test: seluruh data untuk train dan validation (ensemble akhir)."""
        return self.make_fold(self.last_valid + self.cfg.embargo + 1, None, time_steps)

    def last_window(self, fold: Fold) -> np.ndarray:
        """Jendela fitur terbaru (bentuk ``(1, time_steps, n_fitur)``) untuk prediksi ke depan."""
        t = fold.time_steps
        return fold.xs[self.n - t : self.n][None].astype("float32")
