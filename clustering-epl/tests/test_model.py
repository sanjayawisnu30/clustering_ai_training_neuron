"""Uji pipeline clustering: evaluasi k, pemilihan k, dan pencocokan model."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import adjusted_rand_score

from eplcluster.config import ModelConfig
from eplcluster.data import clean_players
from eplcluster.model import (
    elbow_k,
    evaluate_k,
    fit_clustering,
    rank_candidates,
    select_k,
    soft_memberships,
)


@pytest.fixture(scope="module")
def players(raw_players: pd.DataFrame) -> pd.DataFrame:
    return clean_players(raw_players)


@pytest.fixture(scope="module")
def fit(players: pd.DataFrame, small_cfg: ModelConfig):
    return fit_clustering(players, small_cfg)


def test_fit_recovers_the_three_archetypes(players: pd.DataFrame, small_cfg: ModelConfig) -> None:
    result = fit_clustering(players, small_cfg, k=3)
    assert adjusted_rand_score(result.players["Position"], result.labels) > 0.8


def test_automatic_k_stays_within_the_candidate_range(fit, small_cfg: ModelConfig) -> None:
    assert small_cfg.k_min <= fit.k <= small_cfg.k_max
    assert fit.ranks.loc[fit.k, "avg_rank"] == fit.ranks["avg_rank"].min()


def test_features_never_contain_position_or_name(fit) -> None:
    assert not {"Position", "Name"} & set(fit.features.columns)
    assert not any("Position" in c for c in fit.features.columns)


def test_fit_is_deterministic(players: pd.DataFrame, small_cfg: ModelConfig, fit) -> None:
    again = fit_clustering(players, small_cfg)
    assert np.array_equal(fit.labels, again.labels)
    assert np.allclose(fit.z, again.z)


def test_fixed_k_skips_evaluation(players: pd.DataFrame, small_cfg: ModelConfig) -> None:
    result = fit_clustering(players, small_cfg, k=4)
    assert result.k == 4
    assert result.eval_df is None and result.ranks is None
    assert len(set(result.labels)) == 4


def test_invalid_k_is_rejected(players: pd.DataFrame, small_cfg: ModelConfig) -> None:
    with pytest.raises(ValueError, match="k=1"):
        fit_clustering(players, small_cfg, k=1)


def test_positions_filter_restricts_players(players: pd.DataFrame, small_cfg: ModelConfig) -> None:
    result = fit_clustering(players, small_cfg, k=2, positions=["Defender"])
    assert set(result.players["Position"]) == {"Defender"}


def test_too_little_data_raises(players: pd.DataFrame, small_cfg: ModelConfig) -> None:
    with pytest.raises(ValueError, match="tidak cukup"):
        fit_clustering(players.head(2), small_cfg)


def test_evaluate_k_columns_and_ranges(fit) -> None:
    eval_df = fit.eval_df
    assert list(eval_df["k"]) == [2, 3, 4, 5]
    for col in ("inertia", "silhouette", "dbi", "calinski", "stability_ari", "position_ari"):
        assert eval_df[col].notna().all()
    assert eval_df["inertia"].is_monotonic_decreasing
    assert eval_df["stability_ari"].between(-1, 1).all()


def test_position_ari_is_nan_for_single_position(small_cfg: ModelConfig) -> None:
    z = np.random.default_rng(0).normal(size=(40, 3))
    frame = evaluate_k(z, pd.Series(["Defender"] * 40), [2, 3], small_cfg)
    assert frame["position_ari"].isna().all()


def test_rank_candidates_picks_best_average_rank() -> None:
    eval_df = pd.DataFrame(
        {
            "k": [5, 6, 7],
            "silhouette": [0.2, 0.3, 0.1],
            "dbi": [1.5, 1.2, 1.9],
            "calinski": [90.0, 100.0, 80.0],
            "stability_ari": [0.7, 0.9, 0.5],
        }
    )
    ranks = rank_candidates(eval_df, 5, 7)
    assert select_k(ranks) == 6
    assert ranks.loc[6, "avg_rank"] == 1.0


def test_rank_candidates_rejects_empty_range() -> None:
    eval_df = pd.DataFrame({"k": [2, 3], "silhouette": [0.1, 0.2]})
    with pytest.raises(ValueError, match="tidak ada k"):
        rank_candidates(eval_df, 5, 8)


def test_elbow_k_finds_the_bend() -> None:
    ks = list(range(1, 8))
    inertia = [100, 40, 15, 12, 10, 9, 8.5]
    assert elbow_k(ks, inertia) == 3
    assert elbow_k([2, 3], [5, 4]) == 2  # terlalu sedikit titik


def test_soft_memberships_are_probabilities_aligned_with_clusters(fit) -> None:
    proba = soft_memberships(fit.z, fit.pipeline["kmeans"].cluster_centers_)
    assert proba.shape == (len(fit.labels), fit.k)
    assert np.allclose(proba.sum(axis=1), 1.0)
    agreement = (proba.argmax(axis=1) == fit.labels).mean()
    assert agreement > 0.9  # komponen diinisialisasi dari centroid KMeans
