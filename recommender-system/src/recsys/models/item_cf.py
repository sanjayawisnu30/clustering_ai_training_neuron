"""Item-based CF: kemiripan game dari pola user, dijumlahkan atas game yang dimainkan user."""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity


def item_similarity(interactions: csr_matrix) -> np.ndarray:
    """Cosine similarity antar game dari matriks user x game (diagonal dinolkan)."""
    sim = cosine_similarity(interactions.T)
    np.fill_diagonal(sim, 0.0)
    return sim


def item_cf_scores(played: np.ndarray, item_sim: np.ndarray) -> np.ndarray:
    """Skor = jumlah (jam main log x kemiripan) terhadap game yang sudah dimainkan."""
    return played @ item_sim
