"""Fixture bersama: dunia mini (7 user x 6 game) untuk menguji hub tanpa dataset asli."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from recsys.features import content_similarity
from recsys.service import Recommender

DENSE = np.array(
    [
        [3, 2, 0, 0, 0, 0],  # 100
        [3, 2, 1, 0, 0, 0],  # 101
        [2, 3, 0, 0, 0, 0],  # 102
        [0, 0, 3, 2, 0, 0],  # 103
        [0, 0, 2, 3, 1, 0],  # 104
        [0, 0, 0, 0, 3, 2],  # 105
        [3, 0, 0, 0, 0, 1],  # 106
    ],
    dtype=float,
)
USER_IDS = np.array([100, 101, 102, 103, 104, 105, 106])


@pytest.fixture
def items() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "appid": [1, 2, 3, 4, 5, 6],
            "name": [
                "Alpha Quest",
                "Beta Strike",
                "Gamma Racer",
                "Delta Farm",
                "Epsilon Quest",
                "Zeta",
            ],
            "genres": ["RPG", "Action", "Racing", "Simulation", "RPG", "Action"],
            "price": [10.0, 5.0, 0.0, 7.5, 12.0, 3.0],
            "features": [
                "action rpg",
                "action shooter",
                "racing sports",
                "farming sim",
                "action rpg",
                "action shooter",
            ],
        }
    )


@pytest.fixture
def recommender(items: pd.DataFrame) -> Recommender:
    return Recommender(
        csr_matrix(DENSE),
        USER_IDS,
        items,
        content_similarity(items["features"]),
        weights=(1, 1, 1, 2),
        neighbors=3,
    )
