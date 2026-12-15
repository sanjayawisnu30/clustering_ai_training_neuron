"""``ClusterModel``: hasil clustering beserta pertanyaan yang bisa diajukan kepadanya."""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.pipeline import Pipeline

from eplcluster.config import ModelConfig
from eplcluster.features import PER_MATCH_SUFFIX
from eplcluster.model import FitResult, soft_memberships

IDENTITY = ["Name", "Position", "Age", "Appearances"]


def normalize_name(text: str) -> str:
    """Huruf kecil tanpa aksen, agar "hector bellerin" cocok dengan "Héctor Bellerín"."""
    decomposed = unicodedata.normalize("NFKD", str(text))
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch)).casefold().strip()


def clean_feature_name(name: str) -> str:
    return name.replace(PER_MATCH_SUFFIX, "")


@dataclass(eq=False)
class ClusterModel:
    """Model clustering yang sudah dilatih, siap ditanyai."""

    players: pd.DataFrame  # IDENTITY + kolom ``cluster``
    features: pd.DataFrame  # fitur terpilih per penampilan, sejajar dengan ``players``
    z: np.ndarray  # koordinat di ruang PCA
    pipeline: Pipeline  # power -> clip -> pca -> kmeans
    k: int
    cfg: ModelConfig
    proba: np.ndarray  # probabilitas keanggotaan lunak, (n_pemain, k)
    prune_log: pd.DataFrame = field(default_factory=pd.DataFrame)
    eval_df: pd.DataFrame | None = None
    ranks: pd.DataFrame | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------ pembangunan
    @classmethod
    def from_fit(
        cls, fit: FitResult, cfg: ModelConfig, metadata: dict[str, Any] | None = None
    ) -> ClusterModel:
        players = fit.players[IDENTITY].copy()
        players["cluster"] = fit.labels
        centroids = fit.pipeline["kmeans"].cluster_centers_
        return cls(
            players=players,
            features=fit.features,
            z=fit.z,
            pipeline=fit.pipeline,
            k=fit.k,
            cfg=cfg,
            proba=soft_memberships(fit.z, centroids, cfg.seed),
            prune_log=fit.prune_log,
            eval_df=fit.eval_df,
            ranks=fit.ranks,
            metadata=metadata or {},
        )

    # ------------------------------------------------------------------ properti dasar
    @property
    def n_players(self) -> int:
        return len(self.players)

    @property
    def labels(self) -> np.ndarray:
        return self.players["cluster"].to_numpy()

    @property
    def centroids(self) -> np.ndarray:
        return self.pipeline["kmeans"].cluster_centers_

    @property
    def explained_variance(self) -> np.ndarray:
        return self.pipeline["pca"].explained_variance_ratio_

    @cached_property
    def _normalized_names(self) -> list[str]:
        return [normalize_name(n) for n in self.players["Name"]]

    def quality(self) -> dict[str, float]:
        """Ringkasan mutu: silhouette dan DBI pada ruang PCA, jumlah komponen, variance."""
        return {
            "k": self.k,
            "silhouette": float(silhouette_score(self.z, self.labels)),
            "dbi": float(davies_bouldin_score(self.z, self.labels)),
            "n_components": int(self.z.shape[1]),
            "variance_explained": float(self.explained_variance.sum()),
        }

    # ------------------------------------------------------------------ pencarian pemain
    def find(self, query: str, limit: int = 10) -> list[str]:
        """Nama pemain yang cocok dengan ``query`` (tanpa aksen/huruf besar); yang persis dulu."""
        q = normalize_name(query)
        if not q:
            return []
        names = self.players["Name"].tolist()
        exact = [n for n, norm in zip(names, self._normalized_names, strict=True) if norm == q]
        partial = [
            n
            for n, norm in zip(names, self._normalized_names, strict=True)
            if q in norm and n not in exact
        ]
        return (exact + sorted(partial))[:limit]

    def _index_of(self, name: str) -> int:
        q = normalize_name(name)
        exact = [i for i, norm in enumerate(self._normalized_names) if norm == q]
        if len(exact) == 1:
            return exact[0]
        if len(exact) > 1:
            raise ValueError(f"nama '{name}' ambigu ({len(exact)} pemain bernama sama)")
        partial = [i for i, norm in enumerate(self._normalized_names) if q and q in norm]
        if len(partial) == 1:
            return partial[0]
        if not partial:
            raise KeyError(f"pemain '{name}' tidak ada di data")
        options = ", ".join(self.players["Name"].iloc[partial[:5]])
        raise KeyError(f"'{name}' cocok dengan beberapa pemain: {options}")

    def resolve(self, name: str) -> str:
        """Nama resmi pemain untuk ``name`` (tanpa aksen/huruf besar pun boleh)."""
        return str(self.players["Name"].iloc[self._index_of(name)])

    def cluster_of(self, name: str) -> int:
        return int(self.players["cluster"].iloc[self._index_of(name)])

    # ------------------------------------------------------------------ pemain serupa
    def similar_players(
        self,
        name: str,
        top_n: int = 10,
        *,
        same_cluster: bool = False,
        positions: list[str] | None = None,
    ) -> pd.DataFrame:
        """Pemain dengan gaya bermain paling mirip (jarak Euclidean di ruang PCA).

        ``kemiripan`` = 1 / (1 + jarak), antara 0 dan 1 (lebih tinggi = lebih mirip).
        """
        if top_n < 1:
            raise ValueError("top_n minimal 1")
        idx = self._index_of(name)
        dist = np.linalg.norm(self.z - self.z[idx], axis=1)
        mask = np.ones(self.n_players, dtype=bool)
        mask[idx] = False
        if same_cluster:
            mask &= self.labels == self.labels[idx]
        if positions:
            mask &= self.players["Position"].isin(positions).to_numpy()
        order = [i for i in np.argsort(dist) if mask[i]][:top_n]
        frame = self.players.iloc[order][["Name", "Position", "cluster"]].copy()
        frame["jarak"] = dist[order]
        frame["kemiripan"] = 1.0 / (1.0 + dist[order])
        return frame.reset_index(drop=True)

    # ------------------------------------------------------------------ keanggotaan lunak
    def membership(self, name: str) -> pd.Series:
        """Probabilitas pemain pada tiap cluster (Gaussian Mixture berbasis centroid KMeans)."""
        idx = self._index_of(name)
        return pd.Series(self.proba[idx], index=pd.RangeIndex(self.k, name="cluster"), name=name)

    def hybrid_players(
        self, threshold: float | None = None, top: int | None = None
    ) -> pd.DataFrame:
        """Pemain berperan hibrida: probabilitas cluster tertingginya di bawah ``threshold``.

        Diurutkan dari yang paling ambigu. ``cluster`` = label KMeans; ``cluster_1/2`` = dua
        cluster dengan probabilitas lunak tertinggi.
        """
        threshold = self.cfg.soft_threshold if threshold is None else threshold
        order = np.argsort(-self.proba, axis=1)
        first, second = order[:, 0], order[:, 1] if self.k > 1 else order[:, 0]
        rows = np.arange(self.n_players)
        frame = self.players[["Name", "Position", "cluster"]].copy()
        frame["cluster_1"] = first
        frame["peluang_1"] = self.proba[rows, first]
        frame["cluster_2"] = second
        frame["peluang_2"] = self.proba[rows, second]
        out = frame[frame["peluang_1"] < threshold].sort_values("peluang_1")
        return (out.head(top) if top else out).reset_index(drop=True)

    # ------------------------------------------------------------------ profil cluster
    def cluster_sizes(self) -> pd.Series:
        return self.players["cluster"].value_counts().sort_index().rename("ukuran")

    def profile(self) -> pd.DataFrame:
        """Median tiap fitur per cluster dalam satuan asli (per penampilan)."""
        return self.features.assign(cluster=self.labels).groupby("cluster").median()

    def transformed_profile(self) -> pd.DataFrame:
        """Rata-rata fitur setelah transformasi (z-score) per cluster; dasar ciri menonjol."""
        transformed = pd.DataFrame(
            self.pipeline[:2].transform(self.features),  # power, clip
            columns=self.features.columns,
        )
        return transformed.assign(cluster=self.labels).groupby("cluster").mean()

    def summary(self, n_high: int = 3, n_low: int = 2, n_players: int = 5) -> pd.DataFrame:
        """Ringkasan otomatis tiap cluster: ukuran, posisi dominan, ciri menonjol, wakil."""
        prof = self.transformed_profile()
        dist = np.linalg.norm(self.z - self.centroids[self.labels], axis=1)
        rows = []
        for c in range(self.k):
            members = self.players[self.players["cluster"] == c]
            share = members["Position"].value_counts(normalize=True)
            nearest = members.assign(_d=dist[members.index]).nsmallest(n_players, "_d")
            rows.append(
                {
                    "cluster": c,
                    "ukuran": len(members),
                    "posisi dominan": f"{share.index[0]} ({share.iloc[0]:.0%})",
                    "tinggi pada": ", ".join(
                        clean_feature_name(f) for f in prof.loc[c].nlargest(n_high).index
                    ),
                    "rendah pada": ", ".join(
                        clean_feature_name(f) for f in prof.loc[c].nsmallest(n_low).index
                    ),
                    "pemain representatif": ", ".join(nearest["Name"]),
                }
            )
        return pd.DataFrame(rows).set_index("cluster")

    def short_labels(self) -> dict[int, str]:
        """Label singkat per cluster untuk legenda, mis. ``C2 Forward: Goals``."""
        prof = self.transformed_profile()
        labels = {}
        for c in range(self.k):
            members = self.players[self.players["cluster"] == c]
            top_pos = members["Position"].value_counts().index[0]
            top_feat = clean_feature_name(prof.loc[c].idxmax())
            labels[c] = f"C{c} {top_pos}: {top_feat}"
        return labels

    # ------------------------------------------------------------------ untuk grafik
    def coordinates(self) -> pd.DataFrame:
        """Tabel koordinat PC1/PC2 per pemain beserta cluster dan peluang tertingginya."""
        frame = self.players[["Name", "Position", "Appearances", "cluster"]].copy()
        frame["PC1"] = self.z[:, 0]
        frame["PC2"] = self.z[:, 1] if self.z.shape[1] > 1 else 0.0
        frame["peluang"] = self.proba.max(axis=1)
        frame["hibrida"] = frame["peluang"] < self.cfg.soft_threshold
        return frame
