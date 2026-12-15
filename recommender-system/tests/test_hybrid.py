from __future__ import annotations

import numpy as np
import pytest

from recsys.config import COMPONENTS
from recsys.hybrid import blend, normalize_scores, rank_top_n


def test_normalize_scores_scales_to_one_and_zeroes_played() -> None:
    scores = np.array([[4.0, 2.0, 8.0], [-1.0, 3.0, 0.0]])
    played = np.array([[False, False, True], [False, False, False]])
    out = normalize_scores(scores, played)
    assert out[0].tolist() == [1.0, 0.5, 0.0]  # game ke-3 sudah dimainkan -> 0; maksimum baru 4
    assert out[1].tolist() == [0.0, 1.0, 0.0]  # skor negatif jadi 0


def test_normalize_scores_all_zero_row_stays_zero() -> None:
    out = normalize_scores(np.zeros((1, 3)), np.zeros((1, 3), dtype=bool))
    assert not out.any()


def test_blend_is_weighted_average() -> None:
    comps = {name: np.full((1, 2), float(i + 1)) for i, name in enumerate(COMPONENTS)}
    out = blend(comps, (1, 1, 1, 2))
    assert out[0] == pytest.approx([(1 + 2 + 3 + 2 * 4) / 5] * 2)


def test_blend_skips_zero_weights_and_validates_input() -> None:
    comps = {name: np.ones((1, 1)) for name in COMPONENTS}
    assert blend(comps, (0, 0, 0, 3))[0, 0] == pytest.approx(1.0)
    with pytest.raises(ValueError, match="bobot"):
        blend(comps, (1, 1))
    with pytest.raises(ValueError, match="positif"):
        blend(comps, (0, 0, 0, 0))


def test_rank_top_n_orders_descending_and_drops_non_positive() -> None:
    scores = np.array([0.1, 0.9, 0.0, 0.5, -0.2])
    assert rank_top_n(scores, 3).tolist() == [1, 3, 0]
    assert rank_top_n(scores, 10).tolist() == [1, 3, 0]  # hanya skor positif
    assert rank_top_n(np.zeros(4), 2).size == 0


def test_rank_top_n_is_stable_for_ties() -> None:
    assert rank_top_n(np.array([1.0, 1.0, 1.0]), 3).tolist() == [0, 1, 2]
