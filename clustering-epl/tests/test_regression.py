"""Uji regresi pada dataset asli: hasil harus sama dengan yang tercatat di notebook."""

from __future__ import annotations

import pandas as pd
import pytest
from sklearn.metrics import adjusted_rand_score

from eplcluster.config import Paths
from eplcluster.pipeline import fit_model, load_players
from eplcluster.service import ClusterModel

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(not Paths().players_csv.exists(), reason="butuh dataset asli"),
]

NOTEBOOK_CLUSTERS = Paths().artifact_dir / "notebook" / "epl_clusters.csv"


@pytest.fixture(scope="module")
def model() -> ClusterModel:
    return fit_model(load_players())


def test_pipeline_reproduces_the_notebook_headline_numbers(model: ClusterModel) -> None:
    assert model.n_players == 383
    assert model.k == 6
    assert sorted(model.cluster_sizes()) == [35, 39, 49, 67, 76, 117]
    quality = model.quality()
    assert quality["silhouette"] == pytest.approx(0.226, abs=0.005)
    assert quality["n_components"] == 8


def test_only_one_redundant_pair_is_pruned(model: ClusterModel) -> None:
    assert list(model.prune_log["dibuang"]) == ["Clearances /laga"]
    assert model.features.shape[1] == 24


def test_position_never_leaks_into_features(model: ClusterModel) -> None:
    assert not any("Position" in c or "Name" in c for c in model.features.columns)


def test_clusters_are_aligned_with_positions_but_not_identical(model: ClusterModel) -> None:
    ari = adjusted_rand_score(model.players["Position"], model.labels)
    assert 0.2 < ari < 0.5  # searah dengan posisi tetapi menemukan sub-peran


@pytest.mark.skipif(not NOTEBOOK_CLUSTERS.exists(), reason="hasil notebook belum ada")
def test_matches_the_notebook_output_exactly(model: ClusterModel) -> None:
    notebook = pd.read_csv(NOTEBOOK_CLUSTERS).set_index("Name")["cluster"]
    mine = model.players.set_index("Name")["cluster"]
    common = notebook.index.intersection(mine.index)
    assert len(common) == len(notebook) == len(mine)
    assert adjusted_rand_score(notebook.loc[common], mine.loc[common]) == pytest.approx(1.0)


def test_similar_players_are_plausible(model: ClusterModel) -> None:
    similar = model.similar_players("Kante", top_n=5)
    assert (similar["Position"] == "Midfielder").sum() >= 4
    assert model.cluster_of("Kante") == 1  # cluster perebut bola


def test_hybrid_players_exist_and_are_ambiguous(model: ClusterModel) -> None:
    hybrid = model.hybrid_players()
    assert len(hybrid) > 0
    assert (hybrid["peluang_1"] < model.cfg.soft_threshold).all()
