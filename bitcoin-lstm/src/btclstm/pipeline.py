"""Alur data -> model -> artifact: dipakai bersama oleh CLI, uji, dan dashboard."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from btclstm.artifacts import save_report
from btclstm.config import FEATURES, HyperParams, ModelConfig, Paths
from btclstm.data import load_prices
from btclstm.dataset import SeriesData
from btclstm.model import fit_fold, predict_quantiles, save_model
from btclstm.service import BtcReport, ForecastResult, SegmentResult
from btclstm.tuning import tune

logger = logging.getLogger(__name__)

Progress = Callable[[str], None]


def _say(progress: Progress | None, message: str) -> None:
    logger.info(message)
    if progress:
        progress(message)


# ------------------------------------------------------------------------ hyperparameter
def load_best_params(paths: Paths | None = None) -> HyperParams:
    """Hyperparameter hasil tuning bila ada, selain itu konfigurasi awal."""
    paths = paths or Paths()
    if paths.best_params_file.exists():
        return HyperParams.from_dict(json.loads(paths.best_params_file.read_text("utf-8")))
    return HyperParams()


def save_best_params(params: HyperParams, paths: Paths) -> Path:
    paths.artifact_dir.mkdir(parents=True, exist_ok=True)
    paths.best_params_file.write_text(json.dumps(params.as_dict(), indent=2), "utf-8")
    return paths.best_params_file


def tune_and_save(
    paths: Paths | None = None, cfg: ModelConfig | None = None, progress: Progress | None = None
) -> tuple[HyperParams, pd.DataFrame]:
    """Tuning Optuna lalu simpan parameter terbaik ke ``artifacts/best_params.json``."""
    paths = paths or Paths()
    cfg = cfg or ModelConfig()
    data = SeriesData(load_prices(paths), cfg)
    storage = None if cfg.n_trials <= 3 else paths.optuna_db  # uji cepat: tanpa penyimpanan
    best, trials = tune(data, cfg, storage_path=storage, progress=progress)
    save_best_params(best, paths)
    trials.to_csv(paths.trials_csv, index=False)
    return best, trials


# ---------------------------------------------------------------------- walk-forward
def run_segments(
    data: SeriesData, params: HyperParams, cfg: ModelConfig, progress: Progress | None = None
) -> list[SegmentResult]:
    """Latih ulang tiap segmen (multi-seed) dan kumpulkan prediksi kuantil out-of-sample."""
    results = []
    for seg in data.segments():
        n_seeds = cfg.n_seeds_final if seg.name == "Holdout" else cfg.n_seeds_wf
        fold = data.make_fold(seg.start, seg.end, params.time_steps)
        qs = np.stack(
            [
                predict_quantiles(
                    fit_fold(fold, params, cfg.seed + s, cfg), fold.x_te, fold.scaler_y, cfg
                )
                for s in range(n_seeds)
            ]
        )
        results.append(
            SegmentResult(
                name=seg.name,
                start=seg.start,
                end=seg.end,
                dates=fold.dates_te,
                close0=fold.close_te,
                y=fold.y_te_raw,
                y_train=fold.y_tr_raw,
                qs=qs,
                quantiles=cfg.quantiles,
            )
        )
        _say(progress, f"{seg.name}: {n_seeds} seed selesai")
    return results


# ------------------------------------------------------------------ ensemble akhir
def train_final(
    data: SeriesData,
    params: HyperParams,
    cfg: ModelConfig,
    *,
    ensemble_dir: Path | None = None,
    progress: Progress | None = None,
) -> ForecastResult:
    """Latih ensemble pada seluruh data lalu prediksi dari jendela terbaru.

    Bila ``ensemble_dir`` diberikan, model tiap seed dan scaler disimpan di sana.
    """
    fold = data.make_final_fold(params.time_steps)
    x_last = data.last_window(fold)
    quantiles = []
    for s in range(cfg.n_seeds_final):
        model = fit_fold(fold, params, cfg.seed + s, cfg)
        quantiles.append(predict_quantiles(model, x_last, fold.scaler_y, cfg)[0])
        if ensemble_dir is not None:
            save_model(model, Path(ensemble_dir) / f"seed{s}.keras")
        _say(progress, f"Ensemble akhir: seed {s + 1}/{cfg.n_seeds_final} selesai")
    if ensemble_dir is not None:
        joblib.dump(
            {
                "scaler_x": fold.scaler_x,
                "scaler_y": fold.scaler_y,
                "features": list(FEATURES),
                "params": params.as_dict(),
                "cfg": cfg.as_dict(),
            },
            Path(ensemble_dir) / "config.joblib",
        )
    return ForecastResult(
        last_date=pd.Timestamp(data.dates[-1]),
        last_close=float(data.close[-1]),
        q=np.sort(np.mean(quantiles, axis=0), axis=-1),
        quantiles=cfg.quantiles,
        n_seeds=cfg.n_seeds_final,
    )


# ------------------------------------------------------------------------ laporan
def build_report(
    prices: pd.DataFrame,
    params: HyperParams,
    cfg: ModelConfig,
    *,
    ensemble_dir: Path | None = None,
    tuning: pd.DataFrame | None = None,
    progress: Progress | None = None,
) -> BtcReport:
    """Walk-forward + holdout multi-seed + ensemble akhir -> ``BtcReport``."""
    started = time.time()
    data = SeriesData(prices, cfg)
    segments = run_segments(data, params, cfg, progress)
    forecast = train_final(data, params, cfg, ensemble_dir=ensemble_dir, progress=progress)
    return BtcReport(
        prices=data.prices,
        cfg=cfg,
        params=params,
        segments=segments,
        forecast=forecast,
        tuning=tuning,
        metadata={
            "n_rows": data.n,
            "last_data_date": str(pd.Timestamp(data.dates[-1]).date()),
            "seconds": round(time.time() - started, 1),
        },
    )


def build_and_save(
    paths: Paths | None = None,
    cfg: ModelConfig | None = None,
    params: HyperParams | None = None,
    progress: Progress | None = None,
) -> BtcReport:
    """Alur lengkap: CSV -> bersihkan -> walk-forward -> ensemble akhir -> simpan artifact."""
    paths = paths or Paths()
    cfg = cfg or ModelConfig()
    params = params or load_best_params(paths)
    tuning = pd.read_csv(paths.trials_csv) if paths.trials_csv.exists() else None
    report = build_report(
        load_prices(paths),
        params,
        cfg,
        ensemble_dir=paths.ensemble_dir,
        tuning=tuning,
        progress=progress,
    )
    save_report(report, paths.report_file)
    return report
