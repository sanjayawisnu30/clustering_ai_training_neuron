"""``BtcReport``: hasil evaluasi dan prediksi beserta pertanyaan yang bisa diajukan kepadanya.

Kelas di sini murni numpy/pandas (tanpa TensorFlow), jadi dashboard dan CLI bisa memuatnya
tanpa memuat model. Semua prediksi sudah dihitung saat ``build`` dan disimpan di artifact.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from typing import Any

import numpy as np
import pandas as pd

from btclstm.config import HyperParams, ModelConfig
from btclstm.evaluation import backtest, evaluate_q, prob_up

ALL_OOS = "Semua OOS"
STRATEGY = "LSTM"
BUY_HOLD = "Buy & Hold"


def quantile_label(level: float) -> str:
    return f"P{round(level * 100):02d}"


@dataclass(eq=False)
class SegmentResult:
    """Prediksi out-of-sample satu segmen (fold walk-forward atau holdout)."""

    name: str
    start: int
    end: int
    dates: np.ndarray  # tanggal asal prediksi, (N,)
    close0: np.ndarray  # harga Close pada tanggal asal, (N,)
    y: np.ndarray  # log-return kumulatif aktual, (N, H)
    y_train: np.ndarray  # target data train (untuk baseline kuantil historis)
    qs: np.ndarray  # prediksi kuantil tiap seed, (S, N, H, Q)
    quantiles: tuple[float, ...]

    @property
    def n_seeds(self) -> int:
        return int(self.qs.shape[0])

    @cached_property
    def q_ens(self) -> np.ndarray:
        """Ensemble: rata-rata kuantil antar seed (diurutkan agar tidak menyilang), (N, H, Q)."""
        return np.sort(self.qs.mean(axis=0), axis=-1)

    @property
    def period(self) -> str:
        return f"{pd.Timestamp(self.dates[0]).date()} s/d {pd.Timestamp(self.dates[-1]).date()}"

    def evaluate(self, q: np.ndarray | None = None) -> pd.DataFrame:
        """Metrik per horizon untuk ensemble (atau untuk ``q`` bila diberikan)."""
        q = self.q_ens if q is None else q
        return evaluate_q(self.y, q, self.close0, self.y_train, self.quantiles)

    def seed_skills(self) -> np.ndarray:
        """Skill rata-rata (lintas horizon) untuk tiap seed."""
        return np.array([self.evaluate(q)["skill"].mean() for q in self.qs])


@dataclass(frozen=True)
class ForecastResult:
    """Prediksi dari data terbaru: kuantil log-return kumulatif 1..horizon hari ke depan."""

    last_date: pd.Timestamp
    last_close: float
    q: np.ndarray  # (H, Q)
    quantiles: tuple[float, ...]
    n_seeds: int

    @property
    def horizon(self) -> int:
        return int(self.q.shape[0])


@dataclass(eq=False)
class BtcReport:
    """Hasil lengkap: data, evaluasi per segmen, prediksi ke depan, dan metadata."""

    prices: pd.DataFrame
    cfg: ModelConfig
    params: HyperParams
    segments: list[SegmentResult]
    forecast: ForecastResult
    tuning: pd.DataFrame | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------ dasar
    @property
    def quantiles(self) -> tuple[float, ...]:
        return self.cfg.quantiles

    @property
    def segment_names(self) -> list[str]:
        return [s.name for s in self.segments]

    def segment(self, name: str) -> SegmentResult:
        for seg in self.segments:
            if seg.name == name:
                return seg
        raise KeyError(f"segmen '{name}' tidak ada; pilihan: {self.segment_names}")

    @property
    def holdout(self) -> SegmentResult:
        return self.segment("Holdout")

    # ------------------------------------------------------------------ evaluasi
    def horizon_table(self, name: str = "Holdout") -> pd.DataFrame:
        """Metrik per horizon (1..H) untuk ensemble segmen ``name``."""
        return self.segment(name).evaluate()

    def summary_table(self) -> pd.DataFrame:
        """Satu baris per segmen: skill, kalibrasi interval, MAE terhadap naif, dan arah."""
        last = self.cfg.horizon
        rows = []
        for seg in self.segments:
            ens = seg.evaluate()
            seed_skill = seg.seed_skills()
            rows.append(
                {
                    "Segmen": seg.name,
                    "Periode": seg.period,
                    "Seed": seg.n_seeds,
                    "Skill per seed (rata2)": float(seed_skill.mean()),
                    "Skill per seed (std)": float(seed_skill.std()),
                    "Skill ensemble": float(ens["skill"].mean()),
                    "Skill h=1": float(ens.loc[1, "skill"]),
                    f"Skill h={last}": float(ens.loc[last, "skill"]),
                    "Cov90": float(ens["cov90"].mean()),
                    "Cov50": float(ens["cov50"].mean()),
                    "MAE/naif h=1": float(ens.loc[1, "mae_ratio"]),
                    "Arah benar h=1": float(ens.loc[1, "dir_acc"]),
                }
            )
        return pd.DataFrame(rows).set_index("Segmen")

    # ------------------------------------------------------------------ grafik prediksi
    def fan_1d(self, name: str = "Holdout") -> pd.DataFrame:
        """Prediksi 1 hari ke depan (harga): aktual, median, dan batas interval, per tanggal."""
        seg = self.segment(name)
        levels = list(seg.quantiles)
        q1 = seg.q_ens[:, 0, :]
        frame = pd.DataFrame(
            {"Date": pd.to_datetime(seg.dates) + pd.Timedelta(days=1)},
        )
        frame["Aktual"] = seg.close0 * np.exp(seg.y[:, 0])
        for j, level in enumerate(levels):
            frame[quantile_label(level)] = seg.close0 * np.exp(q1[:, j])
        return frame

    def path_forecast(self, name: str, i: int) -> pd.DataFrame:
        """Prediksi 0..H hari dari titik asal ke-``i`` pada segmen ``name`` beserta aktualnya."""
        seg = self.segment(name)
        if not 0 <= i < len(seg.dates):
            raise IndexError(f"indeks asal {i} di luar 0..{len(seg.dates) - 1}")
        c0 = float(seg.close0[i])
        frame = pd.DataFrame({"Hari": np.arange(0, self.cfg.horizon + 1)})
        frame["Aktual"] = np.r_[c0, c0 * np.exp(seg.y[i])]
        for j, level in enumerate(seg.quantiles):
            frame[quantile_label(level)] = np.r_[c0, c0 * np.exp(seg.q_ens[i, :, j])]
        return frame

    # ------------------------------------------------------------------ prediksi ke depan
    def forecast_frame(self) -> pd.DataFrame:
        """Tabel harga prediksi (kuantil) untuk tiap hari ke depan dan peluang naik."""
        fc = self.forecast
        dates = pd.date_range(fc.last_date + pd.Timedelta(days=1), periods=fc.horizon)
        frame = pd.DataFrame(
            fc.last_close * np.exp(fc.q),
            index=pd.Index(dates.date, name="Tanggal"),
            columns=[quantile_label(q) for q in fc.quantiles],
        )
        up = 1.0 - np.array(
            [np.interp(0.0, row, fc.quantiles, left=0.02, right=0.98) for row in fc.q]
        )
        frame["P(naik)"] = up
        return frame

    # ------------------------------------------------------------------ backtest
    def oos_frame(self) -> pd.DataFrame:
        """Prediksi 1 hari ke depan out-of-sample, semua segmen berurutan waktu."""
        parts = []
        for seg in self.segments:
            parts.append(
                pd.DataFrame(
                    {
                        "Date": pd.to_datetime(seg.dates) + pd.Timedelta(days=1),
                        "segmen": seg.name,
                        "r": np.expm1(seg.y[:, 0]),
                        "p_up": prob_up(seg.q_ens[:, 0, :], seg.quantiles),
                    }
                )
            )
        return pd.concat(parts, ignore_index=True)

    def _positions(self, oos: pd.DataFrame, tau: float) -> np.ndarray:
        return (oos["p_up"].to_numpy() > tau).astype(float)

    def backtest_table(self, tau: float = 0.5, fee: float | None = None) -> pd.DataFrame:
        """Metrik strategi (beli bila P(naik) > ``tau``, selain itu tunai) vs buy and hold."""
        fee = self.cfg.fee if fee is None else fee
        oos = self.oos_frame()
        pos = self._positions(oos, tau)
        rows = {}
        groups = [(ALL_OOS, np.ones(len(oos), bool))]
        groups += [(name, (oos["segmen"] == name).to_numpy()) for name in self.segment_names]
        for label, mask in groups:
            r = oos["r"].to_numpy()[mask]
            for strategy, p in ((STRATEGY, pos[mask]), (BUY_HOLD, np.ones(mask.sum()))):
                rows[(label, strategy)] = backtest(p, r, fee, label=label)[0]
        table = pd.DataFrame(rows).T
        table.index.names = ["Segmen", "Strategi"]
        return table

    def equity_curves(
        self, tau: float = 0.5, fee: float | None = None, segment: str = ALL_OOS
    ) -> pd.DataFrame:
        """Kurva ekuitas (modal awal 1) strategi dan buy and hold untuk satu segmen."""
        fee = self.cfg.fee if fee is None else fee
        oos = self.oos_frame()
        mask = (
            np.ones(len(oos), bool) if segment == ALL_OOS else (oos["segmen"] == segment).to_numpy()
        )
        r = oos["r"].to_numpy()[mask]
        pos = self._positions(oos, tau)[mask]
        return pd.DataFrame(
            {
                "Date": oos["Date"].to_numpy()[mask],
                STRATEGY: backtest(pos, r, fee)[1],
                BUY_HOLD: backtest(np.ones(len(r)), r, fee)[1],
            }
        )

    def threshold_sensitivity(
        self, taus: tuple[float, ...] = (0.45, 0.5, 0.55, 0.6), fee: float | None = None
    ) -> pd.DataFrame:
        """Metrik strategi untuk beberapa ambang (eksploratif; jangan dipakai memilih strategi)."""
        fee = self.cfg.fee if fee is None else fee
        oos = self.oos_frame()
        rows = {
            f"P(naik) > {tau:.2f}": backtest(self._positions(oos, tau), oos["r"], fee)[0]
            for tau in taus
        }
        return pd.DataFrame(rows).T
