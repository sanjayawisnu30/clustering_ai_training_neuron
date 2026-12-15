"""Memuat dan membersihkan data pemain."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from eplcluster.config import (
    ADVANCED_STATS,
    DROP_COLUMNS,
    PERCENT_COLUMNS,
    REQUIRED_COLUMNS,
    SHOT_COLUMNS,
)

logger = logging.getLogger(__name__)


def load_raw(path: Path) -> pd.DataFrame:
    """Baca CSV mentah."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"dataset tidak ditemukan: {path}")
    return pd.read_csv(path)


def _to_fraction(series: pd.Series) -> pd.Series:
    """``"45%"`` -> 0.45; kolom yang sudah numerik dibiarkan."""
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(float)
    return pd.to_numeric(series.astype(str).str.rstrip("%"), errors="coerce") / 100


def clean_players(raw: pd.DataFrame, *, impute: bool = True) -> pd.DataFrame:
    """Bersihkan data mentah menjadi satu baris per pemain lapangan.

    Langkah: buang kolom tak relevan dan kiper, ubah persen jadi pecahan, buang kolom
    tembakan, ``Last man tackles`` kosong = 0, lalu statistik lanjutan yang kosong diisi median
    seluruh pemain (``impute=True``) atau barisnya dibuang (``impute=False``, complete-case).
    Median per posisi sengaja tidak dipakai agar ``Position`` tidak bocor ke fitur.
    """
    missing = [c for c in REQUIRED_COLUMNS if c not in raw.columns]
    if missing:
        raise ValueError(f"kolom wajib tidak ada di dataset: {missing}")

    df = raw.drop(columns=[c for c in DROP_COLUMNS if c in raw.columns])
    df = df[df["Position"] != "Goalkeeper"].copy()

    for col in PERCENT_COLUMNS:
        if col in df.columns:
            df[col] = _to_fraction(df[col])
    df = df.drop(columns=[c for c in SHOT_COLUMNS if c in df.columns])

    if "Last man tackles" in df.columns:
        df["Last man tackles"] = df["Last man tackles"].fillna(0)

    advanced = [c for c in ADVANCED_STATS if c in df.columns]
    if impute:
        for col in advanced:
            df[col] = df[col].fillna(df[col].median())
    else:
        df = df.dropna(subset=advanced)

    df = df.dropna(subset=["Age"]).reset_index(drop=True)
    if df["Name"].duplicated().any():
        logger.warning("ada nama pemain ganda; hasil pencarian per nama bisa ambigu")
    return df
