"""Simpan dan muat ``ClusterModel`` agar aplikasi tidak perlu melatih ulang dari CSV.

Catatan keamanan: file artifact memakai pickle (via joblib). Hanya muat file yang Anda buat sendiri.
"""

from __future__ import annotations

import logging
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib

from eplcluster.config import ModelConfig
from eplcluster.service import ClusterModel

logger = logging.getLogger(__name__)

ARTIFACT_VERSION = 1


def save_model(model: ClusterModel, path: Path, metadata: dict[str, Any] | None = None) -> Path:
    """Simpan model beserta pipeline, koordinat, dan keanggotaan lunak."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": ARTIFACT_VERSION,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "metadata": {**model.metadata, **(metadata or {})},
        "cfg": asdict(model.cfg),
        "players": model.players,
        "features": model.features,
        "z": model.z,
        "pipeline": model.pipeline,
        "k": model.k,
        "proba": model.proba,
        "prune_log": model.prune_log,
        "eval_df": model.eval_df,
        "ranks": model.ranks,
    }
    joblib.dump(payload, path, compress=3)
    logger.info("Artifact tersimpan: %s (%.2f MB)", path, path.stat().st_size / 1e6)
    return path


def load_model(path: Path) -> ClusterModel:
    """Muat model dari artifact. Gagal dengan pesan jelas bila format tidak cocok."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"artifact tidak ditemukan: {path}. Jalankan `eplcluster build` dahulu."
        )
    payload = joblib.load(path)
    if not isinstance(payload, dict) or payload.get("version") != ARTIFACT_VERSION:
        raise ValueError(
            f"format artifact di {path} tidak dikenali (butuh versi {ARTIFACT_VERSION}). "
            "Bangun ulang dengan `eplcluster build`."
        )
    return ClusterModel(
        players=payload["players"],
        features=payload["features"],
        z=payload["z"],
        pipeline=payload["pipeline"],
        k=payload["k"],
        cfg=ModelConfig(**payload["cfg"]),
        proba=payload["proba"],
        prune_log=payload["prune_log"],
        eval_df=payload["eval_df"],
        ranks=payload["ranks"],
        metadata={**payload.get("metadata", {}), "created_at": payload.get("created_at")},
    )
