"""Tuning hyperparameter dengan Optuna (TPE) pada fold walk-forward terbaru.

Objektif: rata-rata pinball loss pada periode test fold-fold terbaru di wilayah dev. Holdout akhir
tidak pernah dipakai di sini.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pandas as pd

from btclstm.config import HyperParams, ModelConfig
from btclstm.dataset import SeriesData
from btclstm.model import fit_fold

Progress = Callable[[str], None]


def _suggest(trial) -> HyperParams:
    return HyperParams(
        time_steps=trial.suggest_categorical("time_steps", [20, 30, 60, 90]),
        n_layers=trial.suggest_int("n_layers", 1, 2),
        units=trial.suggest_categorical("units", [32, 64, 128]),
        dropout=trial.suggest_float("dropout", 0.1, 0.4),
        lr=trial.suggest_float("lr", 1e-4, 3e-3, log=True),
        batch_size=trial.suggest_categorical("batch_size", [32, 64, 128]),
    )


def tune(
    data: SeriesData,
    cfg: ModelConfig,
    *,
    storage_path: Path | None = None,
    progress: Progress | None = None,
) -> tuple[HyperParams, pd.DataFrame]:
    """Cari hyperparameter terbaik. ``storage_path`` (SQLite) membuat studi bisa dilanjutkan."""
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    say = progress or (lambda _msg: None)
    segments = data.segments()
    fold_ids = list(range(cfg.n_folds - cfg.n_tune_folds, cfg.n_folds))

    def objective(trial) -> float:
        params = _suggest(trial)
        losses = []
        for k in fold_ids:
            seg = segments[k]
            fold = data.make_fold(seg.start, seg.end, params.time_steps)
            model = fit_fold(fold, params, cfg.seed, cfg)
            losses.append(float(model.evaluate(fold.x_te, fold.y_te, verbose=0)))
        return sum(losses) / len(losses)

    storage = None
    if storage_path is not None:
        Path(storage_path).parent.mkdir(parents=True, exist_ok=True)
        storage = f"sqlite:///{Path(storage_path).as_posix()}"
    study = optuna.create_study(
        study_name=f"btc_quantile_h{cfg.horizon}_v1",
        storage=storage,
        load_if_exists=True,
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=cfg.seed),
    )
    if len(study.trials) == 0:
        study.enqueue_trial(HyperParams().as_dict())  # konfigurasi awal sebagai pembanding

    finished = sum(t.state.is_finished() for t in study.trials)  # trial antrean belum dihitung
    remaining = max(0, cfg.n_trials - finished)
    say(f"Tuning: {finished} trial selesai, {remaining} akan dijalankan")
    study.optimize(
        objective,
        n_trials=remaining,
        callbacks=[lambda _s, t: say(f"  trial {t.number}: loss {t.value:.4f} {t.params}")],
    )
    trials = study.trials_dataframe()
    keep = ["number", "value", *[c for c in trials.columns if c.startswith("params_")]]
    return HyperParams.from_dict(study.best_params), trials[keep]
