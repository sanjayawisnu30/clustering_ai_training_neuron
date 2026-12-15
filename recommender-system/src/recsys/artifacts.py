"""Simpan dan muat ``Recommender`` agar aplikasi tidak perlu membangun ulang dari CSV.

Catatan keamanan: file artifact memakai pickle (via joblib). Hanya muat file yang Anda buat sendiri.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from recsys.service import Recommender

logger = logging.getLogger(__name__)

ARTIFACT_VERSION = 1


def save_recommender(
    recommender: Recommender, path: Path, metadata: dict[str, Any] | None = None
) -> Path:
    """Simpan recommender beserta kemiripan yang sudah dihitung dan bobot hasil tuning."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": ARTIFACT_VERSION,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "metadata": metadata or {},
        "interactions": recommender.interactions,
        "user_ids": recommender.user_ids,
        "items": recommender.items,
        "content_sim": recommender.content_sim.astype(np.float32),
        "item_sim": recommender.item_sim.astype(np.float32),
        "weights": recommender.weights,
        "neighbors": recommender.neighbors,
    }
    joblib.dump(payload, path, compress=3)
    logger.info("Artifact tersimpan: %s (%.1f MB)", path, path.stat().st_size / 1e6)
    return path


def load_recommender(path: Path) -> Recommender:
    """Muat recommender dari artifact. Gagal dengan pesan jelas bila format tidak cocok."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"artifact tidak ditemukan: {path}. Jalankan `recsys build` dahulu."
        )
    payload = joblib.load(path)
    if not isinstance(payload, dict) or payload.get("version") != ARTIFACT_VERSION:
        raise ValueError(
            f"format artifact di {path} tidak dikenali (butuh versi {ARTIFACT_VERSION}). "
            "Bangun ulang dengan `recsys build`."
        )
    return Recommender(
        payload["interactions"],
        payload["user_ids"],
        payload["items"],
        payload["content_sim"],
        weights=payload["weights"],
        neighbors=payload["neighbors"],
        item_sim=payload["item_sim"],
        metadata={**payload.get("metadata", {}), "created_at": payload.get("created_at")},
    )
