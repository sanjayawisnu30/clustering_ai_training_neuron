"""Alur data -> recommender: dipakai bersama oleh CLI, uji, dan aplikasi."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from recsys.artifacts import save_recommender
from recsys.config import COMPONENTS, ModelConfig, Paths
from recsys.data import (
    build_interactions,
    build_item_table,
    interaction_matrix,
    load_catalog,
    load_descriptions,
    load_play_interactions,
    merge_sources,
)
from recsys.features import content_similarity
from recsys.service import Recommender

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PreparedData:
    """Data siap pakai untuk membangun dan mengevaluasi model."""

    items: pd.DataFrame
    interactions: pd.DataFrame  # kolom: userid, appid, hours_played_log, item, u
    user_ids: np.ndarray
    content_sim: np.ndarray

    @property
    def n_users(self) -> int:
        return len(self.user_ids)

    @property
    def n_items(self) -> int:
        return len(self.items)


def prepare_data(paths: Paths | None = None, *, dedupe_catalog: bool = False) -> PreparedData:
    """Muat CSV mentah, bersihkan, gabungkan, dan hitung kemiripan konten."""
    paths = paths or Paths()
    plays = load_play_interactions(paths.user_csv)
    catalog = load_catalog(paths.catalog_csv)
    descriptions = load_descriptions(paths.description_csv)
    merged = merge_sources(plays, catalog, descriptions, dedupe_catalog=dedupe_catalog)
    items = build_item_table(merged)
    interactions, user_ids = build_interactions(merged, items)
    content_sim = content_similarity(items["features"])
    return PreparedData(items, interactions, user_ids, content_sim)


def build_recommender(data: PreparedData, weights: tuple[int, ...], neighbors: int) -> Recommender:
    """Bangun recommender dari seluruh data interaksi."""
    matrix = interaction_matrix(data.interactions, data.n_users, data.n_items)
    return Recommender(
        matrix, data.user_ids, data.items, data.content_sim, weights=weights, neighbors=neighbors
    )


def save_tuning(path: Path, tuning: dict[str, Any]) -> None:
    """Simpan hasil tuning (bobot dan jumlah tetangga) sebagai JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(tuning, indent=2, ensure_ascii=False), encoding="utf-8")


def load_tuning(path: Path) -> dict[str, Any] | None:
    """Muat hasil tuning bila ada."""
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_params(paths: Paths, model_cfg: ModelConfig) -> tuple[tuple[int, ...], int]:
    """Bobot dan jumlah tetangga: dari ``tuning.json`` bila ada, selain itu nilai bawaan."""
    tuning = load_tuning(paths.tuning_file)
    if tuning is None:
        logger.info("tuning.json tidak ada; memakai nilai bawaan")
        return model_cfg.default_weights, model_cfg.default_neighbors
    weights = tuple(int(w) for w in tuning["weights"])
    if len(weights) != len(COMPONENTS):
        raise ValueError(f"tuning.json: butuh {len(COMPONENTS)} bobot")
    return weights, int(tuning["neighbors"])


def build_and_save(paths: Paths | None = None, model_cfg: ModelConfig | None = None) -> Recommender:
    """Alur lengkap: data -> recommender -> artifact."""
    paths = paths or Paths()
    model_cfg = model_cfg or ModelConfig()
    weights, neighbors = resolve_params(paths, model_cfg)
    data = prepare_data(paths)
    recommender = build_recommender(data, weights, neighbors)
    save_recommender(
        recommender,
        paths.artifact_file,
        metadata={"n_users": data.n_users, "n_items": data.n_items, "components": COMPONENTS},
    )
    return recommender
