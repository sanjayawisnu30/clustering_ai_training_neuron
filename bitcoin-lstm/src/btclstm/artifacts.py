"""Simpan dan muat ``BtcReport`` agar dashboard tidak perlu melatih ulang.

Catatan keamanan: file artifact memakai pickle (via joblib). Hanya muat file yang Anda buat sendiri.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from btclstm.config import HyperParams, ModelConfig
from btclstm.service import BtcReport, ForecastResult, SegmentResult

logger = logging.getLogger(__name__)

ARTIFACT_VERSION = 1


def save_report(report: BtcReport, path: Path, metadata: dict[str, Any] | None = None) -> Path:
    """Simpan laporan lengkap (data, prediksi per segmen, prediksi ke depan)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fc = report.forecast
    payload = {
        "version": ARTIFACT_VERSION,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "metadata": {**report.metadata, **(metadata or {})},
        "cfg": report.cfg.as_dict(),
        "params": report.params.as_dict(),
        "prices": report.prices,
        "segments": [
            {
                "name": s.name,
                "start": s.start,
                "end": s.end,
                "dates": s.dates,
                "close0": s.close0,
                "y": s.y,
                "y_train": s.y_train,
                "qs": s.qs,
                "quantiles": list(s.quantiles),
            }
            for s in report.segments
        ],
        "forecast": {
            "last_date": fc.last_date.isoformat(),
            "last_close": fc.last_close,
            "q": fc.q,
            "quantiles": list(fc.quantiles),
            "n_seeds": fc.n_seeds,
        },
        "tuning": report.tuning,
    }
    joblib.dump(payload, path, compress=3)
    logger.info("Artifact tersimpan: %s (%.2f MB)", path, path.stat().st_size / 1e6)
    return path


def load_report(path: Path) -> BtcReport:
    """Muat laporan. Gagal dengan pesan jelas bila file tidak ada atau formatnya salah."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"artifact tidak ditemukan: {path}. Jalankan `btclstm build` dahulu."
        )
    payload = joblib.load(path)
    if not isinstance(payload, dict) or payload.get("version") != ARTIFACT_VERSION:
        raise ValueError(
            f"format artifact di {path} tidak dikenali (butuh versi {ARTIFACT_VERSION}). "
            "Bangun ulang dengan `btclstm build`."
        )
    fc = payload["forecast"]
    tuning = payload.get("tuning")
    return BtcReport(
        prices=payload["prices"],
        cfg=ModelConfig.from_dict(payload["cfg"]),
        params=HyperParams.from_dict(payload["params"]),
        segments=[
            SegmentResult(**{**s, "quantiles": tuple(s["quantiles"])}) for s in payload["segments"]
        ],
        forecast=ForecastResult(
            last_date=pd.Timestamp(fc["last_date"]),
            last_close=float(fc["last_close"]),
            q=fc["q"],
            quantiles=tuple(fc["quantiles"]),
            n_seeds=int(fc["n_seeds"]),
        ),
        tuning=tuning,
        metadata={**payload.get("metadata", {}), "created_at": payload.get("created_at")},
    )
