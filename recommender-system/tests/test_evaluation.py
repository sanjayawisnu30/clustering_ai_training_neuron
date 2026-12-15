from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from recsys.config import EvalConfig
from recsys.evaluation import (
    bootstrap_ci,
    catalog_coverage,
    evaluate_rankings,
    make_split,
    user_metrics,
    weight_grid,
)


def test_user_metrics_known_case() -> None:
    precision, recall, hit, ndcg = user_metrics([2, 5, 1], {2, 1}, k=3)
    assert precision == pytest.approx(2 / 3)
    assert recall == pytest.approx(1.0)
    assert hit == 1.0
    # DCG = 1/log2(2) + 1/log2(4) = 1.5; IDCG = 1 + 1/log2(3)
    assert ndcg == pytest.approx(1.5 / (1 + 1 / np.log2(3)))


def test_user_metrics_perfect_and_miss() -> None:
    assert user_metrics([7, 8], {7, 8}, k=2)[3] == pytest.approx(1.0)
    assert user_metrics([1, 2, 3], {9}, k=3) == (0.0, 0.0, 0.0, 0.0)


def test_user_metrics_short_ranking_is_padded() -> None:
    precision, recall, _, _ = user_metrics([4], {4}, k=5)
    assert precision == pytest.approx(1 / 5)
    assert recall == 1.0


def test_evaluate_rankings_shape() -> None:
    out = evaluate_rankings([np.array([1, 2]), np.array([3])], [{1}, {9}], k=2)
    assert out.shape == (2, 4)
    assert out[0, 2] == 1.0
    assert out[1, 2] == 0.0


def test_bootstrap_ci_constant_and_bounds() -> None:
    mean, half = bootstrap_ci(np.full(50, 0.4))
    assert mean == pytest.approx(0.4)
    assert half == pytest.approx(0.0)
    values = np.random.default_rng(0).random(500)
    mean, half = bootstrap_ci(values)
    assert mean == pytest.approx(values.mean())
    assert 0 < half < 0.1


def test_catalog_coverage() -> None:
    rankings = [np.array([0, 1, 2]), np.array([1, 2, 3])]
    assert catalog_coverage(rankings, k=3, n_items=10) == pytest.approx(0.4)
    assert catalog_coverage(rankings, k=1, n_items=10) == pytest.approx(0.2)


def test_weight_grid_sums_and_size() -> None:
    grid = weight_grid()
    assert len(grid) == 56  # C(5 + 3, 3)
    assert len(set(grid)) == len(grid)
    assert all(sum(w) == 5 and len(w) == 4 for w in grid)
    assert (1, 1, 1, 2) in grid


def _synthetic_interactions(n_users: int = 60, n_items: int = 20) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    rows = []
    for u in range(n_users):
        n = int(rng.integers(1, 9))  # sebagian user sengaja punya < 3 game
        for item in rng.choice(n_items, size=n, replace=False):
            rows.append((u, int(item), float(rng.random() + 0.1)))
    return pd.DataFrame(rows, columns=["u", "item", "hours_played_log"])


def test_split_is_disjoint_complete_and_sized() -> None:
    inter = _synthetic_interactions()
    cfg = EvalConfig(min_games=3, test_frac=0.2)
    split = make_split(inter, 60, 20, cfg)

    counts = inter.groupby("u").size()
    assert set(split.eligible) == set(counts[counts >= 3].index)
    assert set(split.test_sets) == {
        int(u) for u in split.eligible
    }  # hanya user eval yang punya test
    for u, hidden in split.test_sets.items():
        assert len(hidden) == max(1, round(0.2 * counts[u]))
        train_items = set(split.train[u].indices)
        assert not (train_items & hidden)  # tidak ada kebocoran
        all_items = set(inter.loc[inter["u"] == u, "item"])
        assert train_items | hidden == all_items

    # user non-eval tetap utuh di train
    small = counts[counts < 3].index
    assert all(split.train[u].nnz == counts[u] for u in small)


def test_split_val_test_partition_eligible_and_is_deterministic() -> None:
    inter = _synthetic_interactions()
    cfg = EvalConfig()
    a, b = make_split(inter, 60, 20, cfg), make_split(inter, 60, 20, cfg)
    assert np.array_equal(a.val_pos, b.val_pos)
    assert a.test_sets == b.test_sets
    union = np.concatenate([a.val_pos, a.test_pos])
    assert sorted(union) == list(range(len(a.eligible)))
    assert not set(a.val_pos) & set(a.test_pos)


def test_split_changes_with_seed() -> None:
    inter = _synthetic_interactions()
    a = make_split(inter, 60, 20, EvalConfig(seed=1))
    b = make_split(inter, 60, 20, EvalConfig(seed=2))
    assert a.test_sets != b.test_sets
