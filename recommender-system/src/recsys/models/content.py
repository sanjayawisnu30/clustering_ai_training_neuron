"""Content-based: game mirip dengan game yang paling lama dimainkan user."""

from __future__ import annotations

import numpy as np


def seed_scores(played: np.ndarray, content_sim: np.ndarray) -> np.ndarray:
    """Skor kemiripan konten terhadap game "seed" tiap user.

    Args:
        played: matriks (n_user, n_item) jam main log; 0 = belum dimainkan.
        content_sim: matriks kemiripan konten (n_item, n_item).

    Seed adalah game dengan jam main terbanyak. User tanpa riwayat mendapat skor nol.
    """
    seeds = played.argmax(axis=1)
    scores = content_sim[seeds].copy()
    scores[~(played > 0).any(axis=1)] = 0.0
    return scores
