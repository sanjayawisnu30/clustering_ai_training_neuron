"""User-based CF: pinjam game dari user yang mirip, dibobot dengan kemiripannya."""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity


def user_cf_scores(
    queries: csr_matrix,
    interactions: csr_matrix,
    k: int,
    self_rows: np.ndarray | None = None,
    batch_size: int = 512,
) -> np.ndarray:
    """Skor game dari ``k`` user paling mirip (jumlah kemiripan x jam main log).

    Args:
        queries: matriks (n_query, n_item) riwayat user yang dicari rekomendasinya.
        interactions: matriks (n_user, n_item) seluruh user sebagai calon tetangga.
        k: jumlah tetangga.
        self_rows: untuk tiap query, baris di ``interactions`` yang merupakan dirinya sendiri
            (dikeluarkan dari tetangga); -1 berarti tidak ada. ``None`` = tidak ada.
        batch_size: jumlah query per batch agar memori terkendali.

    Returns:
        Matriks (n_query, n_item); nol bila tidak ada tetangga yang relevan.
    """
    n_users = interactions.shape[0]
    k = min(k, n_users - 1)
    out = np.zeros((queries.shape[0], interactions.shape[1]))
    for start in range(0, queries.shape[0], batch_size):
        stop = min(start + batch_size, queries.shape[0])
        sims = cosine_similarity(queries[start:stop], interactions)
        if self_rows is not None:
            own = np.asarray(self_rows[start:stop])
            has_self = own >= 0
            sims[np.flatnonzero(has_self), own[has_self]] = 0.0
        neighbors = np.argpartition(-sims, k, axis=1)[:, :k]
        rows = np.repeat(np.arange(stop - start), k)
        weights = csr_matrix(
            (sims[rows, neighbors.ravel()], (rows, neighbors.ravel())), shape=sims.shape
        )
        out[start:stop] = (weights @ interactions).toarray()
    return out
