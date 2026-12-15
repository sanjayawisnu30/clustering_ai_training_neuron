from __future__ import annotations

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from recsys.models import (
    item_cf_scores,
    item_similarity,
    popularity_scores,
    seed_scores,
    user_cf_scores,
)


def test_popularity_counts_distinct_players(interactions: csr_matrix) -> None:
    assert popularity_scores(interactions).tolist() == [4, 3, 3, 2, 2, 2]


def test_item_similarity_is_symmetric_with_zero_diagonal(interactions: csr_matrix) -> None:
    sim = item_similarity(interactions)
    assert np.allclose(sim, sim.T)
    assert np.all(np.diag(sim) == 0)
    assert sim.min() >= 0


def test_item_cf_scores_sum_similarity_over_played_games() -> None:
    sim = np.array([[0, 0.5, 0.1], [0.5, 0, 0.2], [0.1, 0.2, 0]])
    played = np.array([[2.0, 0.0, 1.0]])
    expected = [2 * 0 + 1 * 0.1, 2 * 0.5 + 1 * 0.2, 2 * 0.1 + 1 * 0]
    assert item_cf_scores(played, sim)[0] == pytest.approx(expected)


def test_seed_scores_use_most_played_game_and_zero_without_history() -> None:
    content_sim = np.array([[1.0, 0.9, 0.1], [0.9, 1.0, 0.2], [0.1, 0.2, 1.0]])
    played = np.array([[1.0, 5.0, 0.0], [0.0, 0.0, 0.0]])
    scores = seed_scores(played, content_sim)
    assert scores[0].tolist() == content_sim[1].tolist()  # seed = game ke-2 (jam terbanyak)
    assert scores[1].tolist() == [0.0, 0.0, 0.0]


def _cf_world() -> csr_matrix:
    # A=[2,1,0], B=[1,2,0] (cos 0.8), C=[0,0,1] (tidak mirip)
    return csr_matrix(np.array([[2.0, 1.0, 0.0], [1.0, 2.0, 0.0], [0.0, 0.0, 1.0]]))


def test_user_cf_excludes_self_when_self_rows_given() -> None:
    matrix = _cf_world()
    queries = matrix[[0]]
    with_self = user_cf_scores(queries, matrix, k=1)
    without_self = user_cf_scores(queries, matrix, k=1, self_rows=np.array([0]))
    assert with_self[0] == pytest.approx([2.0, 1.0, 0.0])  # tetangga terdekat = dirinya sendiri
    assert without_self[0] == pytest.approx([0.8 * 1, 0.8 * 2, 0.0])  # tetangga = user B


def test_user_cf_is_independent_of_batch_size(interactions: csr_matrix) -> None:
    rows = np.arange(interactions.shape[0])
    big = user_cf_scores(interactions, interactions, k=3, self_rows=rows, batch_size=512)
    small = user_cf_scores(interactions, interactions, k=3, self_rows=rows, batch_size=2)
    assert np.allclose(big, small)


def test_user_cf_handles_query_without_history(interactions: csr_matrix) -> None:
    empty = csr_matrix((1, interactions.shape[1]))
    assert not user_cf_scores(empty, interactions, k=3).any()


def test_user_cf_k_larger_than_users_is_clamped(interactions: csr_matrix) -> None:
    scores = user_cf_scores(interactions[[0]], interactions, k=10_000, self_rows=np.array([0]))
    assert scores.shape == (1, interactions.shape[1])
