"""Fitur konten game dan kemiripan antar game."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def content_similarity(features: pd.Series) -> np.ndarray:
    """Cosine similarity antar game dari teks fitur (genre, kategori, tag)."""
    matrix = CountVectorizer().fit_transform(features.fillna(""))
    return cosine_similarity(matrix)
