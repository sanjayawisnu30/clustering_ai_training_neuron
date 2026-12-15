"""Alur data -> model: dipakai bersama oleh CLI, uji, dan aplikasi."""

from __future__ import annotations

import logging

import pandas as pd

from eplcluster.artifacts import save_model
from eplcluster.config import ModelConfig, Paths
from eplcluster.data import clean_players, load_raw
from eplcluster.model import fit_clustering
from eplcluster.service import ClusterModel

logger = logging.getLogger(__name__)


def load_players(paths: Paths | None = None, *, impute: bool = True) -> pd.DataFrame:
    """Muat dan bersihkan data pemain dari ``dataset/``."""
    paths = paths or Paths()
    return clean_players(load_raw(paths.players_csv), impute=impute)


def fit_model(
    players: pd.DataFrame, cfg: ModelConfig | None = None, *, k: int | None = None
) -> ClusterModel:
    """Latih pipeline pada ``players`` lalu bungkus sebagai ``ClusterModel``."""
    cfg = cfg or ModelConfig()
    fit = fit_clustering(players, cfg, k=k)
    return ClusterModel.from_fit(
        fit, cfg, metadata={"n_players_clean": len(players), "n_modelled": len(fit.players)}
    )


def export_tables(model: ClusterModel, paths: Paths) -> None:
    """Tulis hasil cluster dan ringkasannya ke CSV (untuk dibuka di Excel dsb.)."""
    paths.artifact_dir.mkdir(parents=True, exist_ok=True)
    model.players.to_csv(paths.clusters_csv, index=False)
    model.summary().to_csv(paths.summary_csv)


def build_and_save(paths: Paths | None = None, cfg: ModelConfig | None = None) -> ClusterModel:
    """Alur lengkap: CSV -> bersihkan -> latih -> simpan artifact dan CSV hasil."""
    paths = paths or Paths()
    model = fit_model(load_players(paths), cfg)
    save_model(model, paths.artifact_file)
    export_tables(model, paths)
    return model
