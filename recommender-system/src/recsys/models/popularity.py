"""Popularitas: jumlah user berbeda yang memainkan tiap game."""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix


def popularity_scores(interactions: csr_matrix) -> np.ndarray:
    """Skor per game = jumlah user yang pernah memainkannya (vektor panjang ``n_items``)."""
    return np.asarray((interactions > 0).sum(axis=0)).ravel().astype(float)
