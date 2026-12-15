"""Pipeline clustering: preprocessing, evaluasi k, pemilihan k, dan keanggotaan lunak."""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, PowerTransformer

from eplcluster.config import ModelConfig
from eplcluster.features import build_features, prune_correlated

logger = logging.getLogger(__name__)

PREP_STEPS = ("power", "clip", "pca")  # nama langkah di Pipeline, sebelum "kmeans"


def make_preprocessor(cfg: ModelConfig) -> Pipeline:
    """PowerTransformer (Yeo-Johnson, sekaligus standardisasi) -> clip -> PCA."""
    return Pipeline(
        [
            ("power", PowerTransformer(method="yeo-johnson", standardize=True)),
            (
                "clip",
                FunctionTransformer(
                    np.clip, kw_args={"a_min": -cfg.clip_value, "a_max": cfg.clip_value}
                ),
            ),
            ("pca", PCA(n_components=cfg.variance_target, svd_solver="full")),
        ]
    )


def elbow_k(ks: list[int], inertia: Iterable[float]) -> int:
    """Heuristik elbow: titik terjauh dari garis lurus antara k pertama dan terakhir."""
    x = np.asarray(ks, dtype=float)
    y = np.asarray(list(inertia), dtype=float)
    if len(ks) < 3 or np.ptp(y) == 0:
        return int(ks[0])
    x = (x - x.min()) / (x.max() - x.min())
    y = (y - y.min()) / (y.max() - y.min())
    return int(ks[int(np.argmax(np.abs(x + y - 1)))])


def evaluate_k(
    z: np.ndarray,
    positions: pd.Series | None,
    ks: Iterable[int],
    cfg: ModelConfig,
) -> pd.DataFrame:
    """Metrik tiap k: inertia, silhouette, DBI, Calinski-Harabasz, stabilitas, dan ARI vs posisi.

    Stabilitas = rata-rata ARI antara hasil KMeans utama dan KMeans dengan ``n_seeds``
    inisialisasi acak berbeda. ``position_ari`` adalah validasi eksternal (bukan target) dan
    NaN bila hanya ada satu posisi.
    """
    use_position = positions is not None and positions.nunique() > 1
    rows = []
    for k in (k for k in ks if 2 <= k < len(z)):
        km = KMeans(n_clusters=k, random_state=cfg.seed, n_init=cfg.n_init).fit(z)
        labels = km.labels_
        seeds = [
            KMeans(n_clusters=k, random_state=s, n_init=1).fit_predict(z)
            for s in range(1, cfg.n_seeds + 1)
        ]
        rows.append(
            {
                "k": k,
                "inertia": km.inertia_,
                "silhouette": silhouette_score(z, labels),
                "dbi": davies_bouldin_score(z, labels),
                "calinski": calinski_harabasz_score(z, labels),
                "stability_ari": float(np.mean([adjusted_rand_score(labels, s) for s in seeds])),
                "position_ari": (
                    adjusted_rand_score(positions, labels) if use_position else float("nan")
                ),
            }
        )
    if not rows:
        raise ValueError("data terlalu sedikit untuk mengevaluasi jumlah cluster")
    return pd.DataFrame(rows)


def rank_candidates(eval_df: pd.DataFrame, k_min: int, k_max: int) -> pd.DataFrame:
    """Peringkat k kandidat pada silhouette, DBI, Calinski-Harabasz, dan stabilitas."""
    cand = eval_df[eval_df["k"].between(k_min, k_max)].set_index("k")
    if cand.empty:
        raise ValueError(f"tidak ada k dalam rentang {k_min}..{k_max} yang bisa dievaluasi")
    ranks = pd.DataFrame(
        {
            "silhouette": cand["silhouette"].rank(ascending=False),
            "dbi": cand["dbi"].rank(ascending=True),
            "calinski": cand["calinski"].rank(ascending=False),
            "stability": cand["stability_ari"].rank(ascending=False),
        }
    )
    ranks["avg_rank"] = ranks.mean(axis=1)
    return ranks


def select_k(ranks: pd.DataFrame) -> int:
    """k dengan rata-rata peringkat terbaik (seri: k terkecil)."""
    return int(ranks["avg_rank"].idxmin())


@dataclass
class FitResult:
    """Hasil satu kali pencocokan pipeline pada sekumpulan pemain."""

    players: pd.DataFrame  # identitas pemain yang dipakai (index 0..n-1), tanpa label
    features: pd.DataFrame  # fitur terpilih per penampilan, sejajar dengan ``players``
    prune_log: pd.DataFrame
    pipeline: Pipeline  # prep + kmeans
    z: np.ndarray  # ruang PCA
    labels: np.ndarray
    k: int
    eval_df: pd.DataFrame | None
    ranks: pd.DataFrame | None

    @property
    def n_components(self) -> int:
        return int(self.pipeline["pca"].n_components_)


def fit_clustering(
    players: pd.DataFrame,
    cfg: ModelConfig | None = None,
    *,
    k: int | None = None,
    positions: Iterable[str] | None = None,
) -> FitResult:
    """Jalankan seluruh pipeline pada ``players`` (hasil ``clean_players``).

    ``k=None`` memilih k lewat evaluasi metrik di rentang ``cfg.k_min..cfg.k_max``; ``k`` yang
    diberikan melewati evaluasi. ``positions`` membatasi pemain ke posisi tertentu.
    """
    cfg = cfg or ModelConfig()
    if positions is not None:
        players = players[players["Position"].isin(list(positions))]
    df_model, x_all = build_features(
        players, cfg.min_appearances, use_advanced_stats=cfg.use_advanced_stats
    )
    features, prune_log = prune_correlated(x_all, cfg.corr_threshold)
    if len(df_model) < 3 or features.shape[1] < 2:
        raise ValueError(
            f"data tidak cukup untuk clustering ({len(df_model)} pemain, {features.shape[1]} fitur)"
        )

    prep = make_preprocessor(cfg)
    z = prep.fit_transform(features)

    eval_df = ranks = None
    if k is None:
        eval_df = evaluate_k(z, df_model["Position"], cfg.eval_ks, cfg)
        ranks = rank_candidates(eval_df, cfg.k_min, cfg.k_max)
        k = select_k(ranks)
        logger.info("k terpilih: %d", k)
    if not 2 <= k < len(df_model):
        raise ValueError(f"k={k} tidak valid untuk {len(df_model)} pemain")

    pipeline = Pipeline(
        [*prep.steps, ("kmeans", KMeans(n_clusters=k, random_state=cfg.seed, n_init=cfg.n_init))]
    )
    pipeline.fit(features)
    return FitResult(
        players=df_model,
        features=features,
        prune_log=prune_log,
        pipeline=pipeline,
        z=pipeline[:-1].transform(features),
        labels=pipeline["kmeans"].labels_,
        k=k,
        eval_df=eval_df,
        ranks=ranks,
    )


def soft_memberships(z: np.ndarray, centroids: np.ndarray, seed: int = 0) -> np.ndarray:
    """Probabilitas keanggotaan tiap pemain pada tiap cluster (Gaussian Mixture).

    Komponen diinisialisasi dari centroid KMeans (``means_init``) sehingga kolom ke-c
    bersesuaian dengan cluster c. Kovarians diagonal agar stabil pada cluster kecil.
    """
    gmm = GaussianMixture(
        n_components=len(centroids),
        covariance_type="diag",
        means_init=centroids,
        reg_covar=1e-3,
        random_state=seed,
    ).fit(z)
    return gmm.predict_proba(z)
