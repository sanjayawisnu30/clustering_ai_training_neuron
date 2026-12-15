"""Kelas ``Recommender``: antarmuka rekomendasi untuk satu user atau daftar game favorit."""

from __future__ import annotations

import logging
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from recsys.config import COMPONENT_LABELS, COMPONENTS, ModelConfig
from recsys.data import normalize_name
from recsys.hybrid import blend, normalize_scores, rank_top_n
from recsys.models import (
    item_cf_scores,
    item_similarity,
    popularity_scores,
    seed_scores,
    user_cf_scores,
)

logger = logging.getLogger(__name__)

DISPLAY_COLUMNS = ("name", "genres", "price")


@dataclass(frozen=True)
class Explanation:
    """Rincian skor hybrid untuk top-N game satu user.

    Semua tabel sejajar baris-per-baris dengan ``games`` (urut dari skor tertinggi) dan memakai
    label komponen (``COMPONENT_LABELS``) sebagai kolom.
    """

    games: pd.DataFrame  # kolom tampilan (name, genres, price bila ada)
    raw: pd.DataFrame  # skor mentah tiap komponen (satuannya berbeda-beda)
    normalized: pd.DataFrame  # skor tiap komponen setelah diskalakan 0..1
    contribution: pd.DataFrame  # proporsi bobot x skor ternormalisasi
    score: pd.Series  # skor akhir hybrid
    weights: tuple[float, ...]  # proporsi bobot yang dipakai (jumlah = 1)


class Recommender:
    """Hybrid recommender (popularitas + content-based + user-based CF + item-based CF).

    Args:
        interactions: matriks (n_user, n_item) jam main log.
        user_ids: id user untuk tiap baris ``interactions``.
        items: tabel item (satu baris per kolom ``interactions``) dengan kolom ``name``.
        content_sim: kemiripan konten (n_item, n_item).
        weights: bobot komponen (urutan ``COMPONENTS``), bilangan bulat non-negatif.
        neighbors: jumlah tetangga untuk user-based CF.
        item_sim: kemiripan item-item yang sudah dihitung (opsional; dihitung bila kosong).
        metadata: keterangan bebas (mis. waktu build) yang ikut tersimpan di artifact.
    """

    def __init__(
        self,
        interactions: csr_matrix,
        user_ids: Sequence[int] | np.ndarray,
        items: pd.DataFrame,
        content_sim: np.ndarray,
        *,
        weights: Sequence[int],
        neighbors: int,
        item_sim: np.ndarray | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        n_users, n_items = interactions.shape
        if len(user_ids) != n_users:
            raise ValueError("jumlah user_ids tidak sama dengan baris interactions")
        if len(items) != n_items:
            raise ValueError("jumlah items tidak sama dengan kolom interactions")
        if content_sim.shape != (n_items, n_items):
            raise ValueError("content_sim harus berukuran (n_item, n_item)")
        if len(weights) != len(COMPONENTS):
            raise ValueError(f"butuh {len(COMPONENTS)} bobot")
        self.interactions = interactions.tocsr()
        self.user_ids = np.asarray(user_ids)
        self.items = items.reset_index(drop=True)
        self.content_sim = content_sim
        self.weights = tuple(int(w) for w in weights)
        self.neighbors = int(neighbors)
        self.metadata: dict[str, Any] = dict(metadata or {})
        self.item_sim = item_similarity(self.interactions) if item_sim is None else item_sim
        self.popularity = popularity_scores(self.interactions)
        self._user_row = {int(u): i for i, u in enumerate(self.user_ids)}
        self._name_index: dict[str, int] = {}
        for i, name in enumerate(self.items["name"]):
            self._name_index.setdefault(normalize_name(str(name)), i)

    @property
    def n_items(self) -> int:
        return self.interactions.shape[1]

    @property
    def n_users(self) -> int:
        return self.interactions.shape[0]

    # ------------------------------------------------------------------ skor
    def raw_component_scores(
        self,
        played: np.ndarray,
        self_rows: np.ndarray | None = None,
        neighbors: int | None = None,
    ) -> dict[str, np.ndarray]:
        """Skor mentah tiap komponen (satuan berbeda-beda, belum disamakan skalanya).

        Args:
            played: matriks (n_query, n_item) jam main log; 0 = belum dimainkan.
            self_rows: baris diri sendiri di ``interactions`` untuk tiap query (-1 = tidak ada).
            neighbors: menimpa jumlah tetangga bawaan (dipakai saat tuning).
        """
        return {
            "popularity": np.tile(self.popularity, (played.shape[0], 1)),
            "content": seed_scores(played, self.content_sim),
            "user_cf": user_cf_scores(
                csr_matrix(played), self.interactions, neighbors or self.neighbors, self_rows
            ),
            "item_cf": item_cf_scores(played, self.item_sim),
        }

    def component_scores(
        self,
        played: np.ndarray,
        self_rows: np.ndarray | None = None,
        neighbors: int | None = None,
    ) -> dict[str, np.ndarray]:
        """Skor tiap komponen yang sudah dinormalisasi 0..1 per user (game dimainkan = 0)."""
        raw = self.raw_component_scores(played, self_rows, neighbors)
        played_mask = played > 0
        return {name: normalize_scores(raw[name], played_mask) for name in COMPONENTS}

    # ------------------------------------------------------------- rekomendasi
    def recommend(self, user_id: int, top_n: int = 10) -> pd.DataFrame:
        """Rekomendasi untuk user yang ada di data (game yang sudah dimainkan dikeluarkan)."""
        row = self._user_row.get(int(user_id))
        if row is None:
            raise KeyError(
                f"user {user_id} tidak ada di data; pakai recommend_from_games() untuk user baru"
            )
        played = self.interactions[row].toarray().ravel()
        return self._recommend_vector(played, self_row=row, top_n=top_n)

    def recommend_from_games(
        self, game_names: Iterable[str], top_n: int = 10, hours: float | None = None
    ) -> pd.DataFrame:
        """Rekomendasi untuk user baru dari daftar game favorit (jam main dianggap sama).

        Nama yang tidak dikenali diabaikan; daftarnya ada di ``result.attrs["unknown"]``.
        Tanpa game yang dikenali, hasilnya hanya berdasarkan popularitas.
        """
        hours = ModelConfig().default_hours if hours is None else hours
        played = np.zeros(self.n_items)
        unknown: list[str] = []
        for name in game_names:
            idx = self._name_index.get(normalize_name(name))
            if idx is None:
                unknown.append(name)
            else:
                played[idx] = np.log1p(hours)
        if unknown:
            logger.warning("Game tidak dikenali (diabaikan): %s", unknown)
        frame = self._recommend_vector(played, self_row=None, top_n=top_n)
        frame.attrs["unknown"] = unknown
        return frame

    def explain(
        self, user_id: int, top_n: int = 10, weights: Sequence[float] | None = None
    ) -> Explanation:
        """Rincian skor top-N untuk user di data; ``weights`` menimpa bobot model (what-if)."""
        row = self._row_of(user_id)
        played = self.interactions[row].toarray().ravel()
        raw = self.raw_component_scores(played[None, :], np.array([row]))
        norm = {name: normalize_scores(raw[name], played[None, :] > 0) for name in COMPONENTS}
        used = tuple(self.weights) if weights is None else tuple(weights)
        score = blend(norm, used)[0]
        top = rank_top_n(score, top_n)
        share = np.asarray(used, dtype=float) / sum(used)
        labels = [COMPONENT_LABELS[name] for name in COMPONENTS]
        raw_table = pd.DataFrame(
            {lab: raw[name][0][top] for lab, name in zip(labels, COMPONENTS, strict=True)}
        )
        norm_table = pd.DataFrame(
            {lab: norm[name][0][top] for lab, name in zip(labels, COMPONENTS, strict=True)}
        )
        games = self.items.iloc[top][[c for c in DISPLAY_COLUMNS if c in self.items]]
        return Explanation(
            games=games.reset_index(drop=True),
            raw=raw_table,
            normalized=norm_table,
            contribution=norm_table * share,
            score=pd.Series(score[top], name="skor"),
            weights=tuple(float(x) for x in share),
        )

    def recommend_by_component(self, user_id: int, top_n: int = 5) -> dict[str, list[str]]:
        """Daftar saran tiap komponen yang berdiri sendiri (untuk dibandingkan dengan hybrid)."""
        row = self._row_of(user_id)
        played = self.interactions[row].toarray().ravel()
        comps = self.component_scores(played[None, :], np.array([row]))
        names = self.items["name"].astype(str).to_numpy()
        return {
            COMPONENT_LABELS[name]: names[rank_top_n(comps[name][0], top_n)].tolist()
            for name in COMPONENTS
        }

    def known_games(self) -> list[str]:
        """Daftar nama game yang bisa dipakai sebagai masukan."""
        return self.items["name"].astype(str).tolist()

    def has_user(self, user_id: int) -> bool:
        """Apakah user ada di data interaksi."""
        return int(user_id) in self._user_row

    def history_size(self, user_id: int) -> int:
        """Jumlah game berbeda yang pernah dimainkan user."""
        return int(self.interactions[self._row_of(user_id)].nnz)

    def played_games(self, user_id: int, top_n: int = 5) -> list[str]:
        """Game yang paling lama dimainkan user (untuk konteks tampilan)."""
        vec = self.interactions[self._row_of(user_id)]
        order = vec.indices[np.argsort(-vec.data)][:top_n]
        return self.items["name"].iloc[order].astype(str).tolist()

    # ---------------------------------------------------------------- internal
    def _row_of(self, user_id: int) -> int:
        row = self._user_row.get(int(user_id))
        if row is None:
            raise KeyError(f"user {user_id} tidak ada di data")
        return row

    def _recommend_vector(
        self, played: np.ndarray, self_row: int | None, top_n: int
    ) -> pd.DataFrame:
        self_rows = None if self_row is None else np.array([self_row])
        comps = self.component_scores(played[None, :], self_rows)
        has_history = bool((played > 0).any())
        score = blend(comps, self.weights)[0] if has_history else comps["popularity"][0]
        top = rank_top_n(score, top_n)
        weights = np.asarray(self.weights, dtype=float) / sum(self.weights)
        contrib = np.vstack(
            [w * comps[name][0][top] for w, name in zip(weights, COMPONENTS, strict=True)]
        )
        if has_history:
            labels = [COMPONENT_LABELS[COMPONENTS[j]] for j in contrib.argmax(axis=0)]
        else:
            labels = [COMPONENT_LABELS["popularity"]] * len(top)
        frame = self.items.iloc[top][[c for c in DISPLAY_COLUMNS if c in self.items]].copy()
        frame["skor"] = np.round(score[top], 4)
        frame["dorongan_utama"] = labels
        return frame.reset_index(drop=True)
