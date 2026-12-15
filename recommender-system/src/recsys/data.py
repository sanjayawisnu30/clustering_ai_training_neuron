"""Memuat, membersihkan, dan menggabungkan data Steam.

Bagian yang spesifik dataset Steam sengaja dikumpulkan di modul ini; model dan evaluasi hanya
bekerja pada matriks interaksi dan tabel item.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

logger = logging.getLogger(__name__)

PLAY = "play"
USER_COLUMNS = ["userid", "game_name", "behavior_name", "hours_played", "drop_column"]


def normalize_name(name: str) -> str:
    """Normalisasi nama game agar bisa dicocokkan antar dataset (huruf kecil, tanpa simbol)."""
    name = re.sub(r"[^a-z0-9 ]", "", name.lower())
    return re.sub(r"\s+", " ", name).strip()


def load_play_interactions(path: Path) -> pd.DataFrame:
    """Muat data user dan simpan hanya baris ``play`` (purchase tidak membuktikan dimainkan)."""
    df = pd.read_csv(path, header=None, names=USER_COLUMNS).drop(columns="drop_column")
    df = df[df["behavior_name"] == PLAY].copy()
    df["hours_played_log"] = np.log1p(df["hours_played"])
    df["game_norm"] = df["game_name"].map(normalize_name)
    logger.info("Interaksi play: %d baris, %d user", len(df), df["userid"].nunique())
    return df


def load_catalog(path: Path) -> pd.DataFrame:
    """Muat katalog game; baris tanpa developer/publisher dibuang."""
    df = pd.read_csv(path).dropna(subset=["developer", "publisher"]).copy()
    df["game_norm"] = df["name"].map(normalize_name)
    logger.info("Katalog: %d game", len(df))
    return df


def load_descriptions(path: Path) -> pd.DataFrame:
    """Muat deskripsi singkat game."""
    return pd.read_csv(path)[["steam_appid", "short_description"]]


def merge_sources(
    plays: pd.DataFrame,
    catalog: pd.DataFrame,
    descriptions: pd.DataFrame,
    *,
    dedupe_catalog: bool = False,
) -> pd.DataFrame:
    """Gabungkan interaksi, katalog, dan deskripsi (left join pada nama ternormalisasi).

    ``dedupe_catalog=True`` membuang nama ganda di katalog sebelum merge. Nilai bawaan False
    mempertahankan perilaku notebook (nama ganda sedikit menambah baris interaksi).
    """
    if dedupe_catalog:
        catalog = catalog.drop_duplicates("game_norm")
    merged = plays.merge(catalog, on="game_norm", how="left")
    merged = merged.merge(descriptions, left_on="appid", right_on="steam_appid", how="left")
    coverage = merged["genres"].notna().mean()
    logger.info("Coverage merge: %.1f%% baris", coverage * 100)
    return merged


def build_item_table(merged: pd.DataFrame) -> pd.DataFrame:
    """Tabel satu baris per game (hanya game yang ter-merge) beserta teks fitur konten."""
    matched = merged.dropna(subset=["appid"]).copy()
    matched["appid"] = matched["appid"].astype(int)
    text = (
        matched["genres"].fillna("")
        + " "
        + matched["categories"].fillna("")
        + " "
        + matched["steamspy_tags"].fillna("")
    )
    matched["features"] = text.str.replace(";", " ", regex=False)
    columns = ["appid", "name", "genres", "price", "short_description", "features"]
    items = matched[columns].drop_duplicates("appid").reset_index(drop=True)
    logger.info("Item unik: %d game", len(items))
    return items


def build_interactions(
    merged: pd.DataFrame, items: pd.DataFrame
) -> tuple[pd.DataFrame, np.ndarray]:
    """Interaksi unik user-game (jam log maksimum) dengan indeks baris ``u`` dan kolom ``item``.

    Mengembalikan tabel interaksi dan array ``user_ids`` terurut (indeks ``u`` = posisi di array).
    """
    item_pos = {int(appid): i for i, appid in enumerate(items["appid"])}
    inter = (
        merged[["userid", "appid", "hours_played_log"]]
        .dropna()
        .assign(appid=lambda d: d["appid"].astype(int))
        .groupby(["userid", "appid"], as_index=False)["hours_played_log"]
        .max()
    )
    inter = inter[inter["appid"].isin(item_pos)].reset_index(drop=True)
    inter["item"] = inter["appid"].map(item_pos)
    user_ids = np.sort(inter["userid"].unique())
    inter["u"] = inter["userid"].map({int(u): i for i, u in enumerate(user_ids)})
    return inter, user_ids


def interaction_matrix(inter: pd.DataFrame, n_users: int, n_items: int) -> csr_matrix:
    """Matriks user x game (nilai = jam main log) dari tabel interaksi."""
    return csr_matrix(
        (inter["hours_played_log"], (inter["u"], inter["item"])), shape=(n_users, n_items)
    )
