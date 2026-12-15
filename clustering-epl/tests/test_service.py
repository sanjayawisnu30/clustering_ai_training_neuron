"""Uji ClusterModel: pencarian, pemain serupa, keanggotaan lunak, ringkasan."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from eplcluster.config import ModelConfig
from eplcluster.data import clean_players
from eplcluster.pipeline import fit_model
from eplcluster.service import ClusterModel, normalize_name


@pytest.fixture(scope="module")
def model(raw_players: pd.DataFrame, small_cfg: ModelConfig) -> ClusterModel:
    return fit_model(clean_players(raw_players), small_cfg)


def a_defender(model: ClusterModel) -> str:
    return model.players.loc[model.players["Position"] == "Defender", "Name"].iloc[0]


def test_normalize_name_strips_accents_and_case() -> None:
    assert normalize_name("Héctor Bellerín") == "hector bellerin"
    assert normalize_name("  N'Golo Kanté ") == "n'golo kante"


def test_find_is_accent_and_case_insensitive(model: ClusterModel) -> None:
    name = a_defender(model)
    assert model.find(name.upper())[0] == name
    assert model.find("def player 0")  # sebagian nama
    assert model.find("   ") == []
    assert model.find("tidak ada orang ini") == []


def test_exact_match_comes_before_partial(model: ClusterModel) -> None:
    present = set(model.players["Name"])
    assert "Def Player 05" in present
    assert model.find("Def Player 05")[0] == "Def Player 05"


def test_resolve_and_unknown_player(model: ClusterModel) -> None:
    assert model.resolve("def player 05") == "Def Player 05"
    with pytest.raises(KeyError, match="tidak ada di data"):
        model.resolve("Zzzz Qqqq")


def test_ambiguous_partial_match_lists_options(model: ClusterModel) -> None:
    with pytest.raises(KeyError, match="cocok dengan beberapa pemain"):
        model.resolve("Player")


def test_similar_players_excludes_self_and_is_sorted(model: ClusterModel) -> None:
    name = a_defender(model)
    similar = model.similar_players(name, top_n=5)
    assert name not in set(similar["Name"])
    assert len(similar) == 5
    assert similar["jarak"].is_monotonic_increasing
    assert similar["kemiripan"].between(0, 1).all()
    # tetangga terdekat seorang bek hampir pasti sesama bek (arketipe sintetis jelas)
    assert (similar["Position"] == "Defender").mean() >= 0.8


def test_similar_players_same_cluster_and_position_filters(model: ClusterModel) -> None:
    name = a_defender(model)
    own = model.cluster_of(name)
    same = model.similar_players(name, top_n=10, same_cluster=True)
    assert (same["cluster"] == own).all()
    forwards = model.similar_players(name, top_n=5, positions=["Forward"])
    assert set(forwards["Position"]) == {"Forward"}


def test_similar_players_rejects_bad_top_n(model: ClusterModel) -> None:
    with pytest.raises(ValueError, match="top_n"):
        model.similar_players(a_defender(model), top_n=0)


def test_membership_is_a_probability_vector(model: ClusterModel) -> None:
    member = model.membership(a_defender(model))
    assert len(member) == model.k
    assert member.sum() == pytest.approx(1.0)
    assert int(member.idxmax()) == model.cluster_of(a_defender(model))


def test_hybrid_players_are_below_threshold_and_sorted(model: ClusterModel) -> None:
    frame = model.hybrid_players(threshold=0.99)
    assert (frame["peluang_1"] < 0.99).all()
    assert frame["peluang_1"].is_monotonic_increasing
    assert (frame["peluang_1"] >= frame["peluang_2"]).all()
    assert model.hybrid_players(threshold=0.0).empty
    assert len(model.hybrid_players(threshold=1.01, top=3)) == 3


def test_summary_has_one_row_per_cluster(model: ClusterModel) -> None:
    summary = model.summary()
    assert list(summary.index) == list(range(model.k))
    assert summary["ukuran"].sum() == model.n_players
    assert (summary["pemain representatif"].str.len() > 0).all()


def test_profile_and_sizes(model: ClusterModel) -> None:
    assert model.profile().shape == (model.k, model.features.shape[1])
    assert model.cluster_sizes().sum() == model.n_players
    assert set(model.short_labels()) == set(range(model.k))


def test_coordinates_table(model: ClusterModel) -> None:
    coords = model.coordinates()
    assert {"Name", "Position", "cluster", "PC1", "PC2", "peluang", "hibrida"} <= set(coords)
    assert len(coords) == model.n_players
    assert coords["peluang"].between(0, 1).all()


def test_quality_reports_main_numbers(model: ClusterModel) -> None:
    quality = model.quality()
    assert quality["k"] == model.k
    assert -1 <= quality["silhouette"] <= 1
    assert quality["n_components"] == model.z.shape[1]
    assert 0.79 <= quality["variance_explained"] <= 1.0
    assert np.isfinite(quality["dbi"])
