"""Uji analisis lanjutan: sensitivitas, dampak imputasi, clustering per posisi."""

from __future__ import annotations

import pandas as pd
import pytest

from eplcluster.analysis import (
    agreement,
    cluster_by_position,
    compare_imputation,
    sensitivity_analysis,
)
from eplcluster.config import ModelConfig
from eplcluster.data import clean_players
from eplcluster.model import fit_clustering


@pytest.fixture(scope="module")
def players(raw_players: pd.DataFrame) -> pd.DataFrame:
    return clean_players(raw_players)


def test_agreement_is_one_for_identical_and_handles_partial_overlap() -> None:
    a = pd.Series([0, 0, 1, 1], index=list("abcd"))
    renamed = pd.Series([5, 5, 9, 9], index=list("abcd"))  # label berbeda, kelompok sama
    assert agreement(a, renamed) == (1.0, 4)
    ari, n = agreement(a, pd.Series([0, 1], index=["a", "z"]))
    assert n == 1 and pd.isna(ari)


def test_sensitivity_has_baseline_row_and_grid_rows(
    players: pd.DataFrame, small_cfg: ModelConfig
) -> None:
    grid = {"min_appearances": (3, 10), "seed": (1,)}
    table = sensitivity_analysis(players, small_cfg, grid)
    assert list(table["parameter"]) == ["baseline", "min_appearances", "min_appearances", "seed"]
    baseline = table.iloc[0]
    assert baseline["ari_k_tetap"] == 1.0 and baseline["ari_k_otomatis"] == 1.0
    assert (table["n_bersama"] > 0).all()
    assert table["ari_k_tetap"].between(-1, 1).all()


def test_sensitivity_reuses_a_given_baseline(players: pd.DataFrame, small_cfg: ModelConfig) -> None:
    base = fit_clustering(players, small_cfg)
    table = sensitivity_analysis(players, small_cfg, {"seed": (1,)}, base=base)
    assert table.iloc[0]["k_terpilih"] == base.k


def test_sensitivity_rejects_unknown_parameter(
    players: pd.DataFrame, small_cfg: ModelConfig
) -> None:
    with pytest.raises(ValueError, match="parameter tidak dikenal"):
        sensitivity_analysis(players, small_cfg, {"bukan_parameter": (1,)})


def test_compare_imputation_counts_and_shares(
    raw_players: pd.DataFrame, small_cfg: ModelConfig
) -> None:
    result = compare_imputation(raw_players, small_cfg)
    assert 0 < result.n_imputed < result.n_modelled
    assert result.n_complete < result.n_modelled
    assert result.n_common <= result.n_complete
    assert -1 <= result.ari_k_tetap <= 1
    assert result.imputed_share.between(0, 1).all()
    assert len(result.imputed_share) == result.k_base
    assert "pemain complete-case" in result.as_frame().index


def test_cluster_by_position_returns_one_model_per_position(
    players: pd.DataFrame, small_cfg: ModelConfig
) -> None:
    models = cluster_by_position(players, small_cfg, k_range=(2, 3))
    assert set(models) == {"Defender", "Forward", "Midfielder"}
    for position, model in models.items():
        assert set(model.players["Position"]) == {position}
        assert 2 <= model.k <= 3
        assert model.metadata["position"] == position


def test_cluster_by_position_skips_small_positions(players: pd.DataFrame) -> None:
    cfg = ModelConfig(min_cluster_players=10_000, k_eval_max=4, n_seeds=2, n_init=2)
    assert cluster_by_position(players, cfg) == {}
