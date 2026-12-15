"""Penggabungan skor komponen menjadi satu skor hybrid."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from recsys.config import COMPONENTS


def normalize_scores(scores: np.ndarray, played_mask: np.ndarray) -> np.ndarray:
    """Skala 0..1 per baris: buang game yang sudah dimainkan, skor negatif jadi 0, bagi maksimum."""
    out = np.where(played_mask, 0.0, np.clip(scores, 0, None))
    peak = out.max(axis=1, keepdims=True)
    return out / np.where(peak > 0, peak, 1.0)


def blend(components: Mapping[str, np.ndarray], weights: Sequence[int]) -> np.ndarray:
    """Jumlah berbobot skor komponen (urutan bobot mengikuti ``COMPONENTS``)."""
    if len(weights) != len(COMPONENTS):
        raise ValueError(f"butuh {len(COMPONENTS)} bobot, diterima {len(weights)}")
    total = float(sum(weights))
    if total <= 0:
        raise ValueError("jumlah bobot harus positif")
    return sum(
        (w / total) * components[name] for w, name in zip(weights, COMPONENTS, strict=True) if w
    )


def rank_top_n(scores: np.ndarray, n: int) -> np.ndarray:
    """Indeks ``n`` skor tertinggi (terurut menurun); skor <= 0 tidak direkomendasikan."""
    size = scores.shape[0]
    n = min(n, size)
    top = np.arange(size) if n >= size else np.argpartition(-scores, n)[:n]
    top = top[np.argsort(-scores[top], kind="stable")]
    return top[scores[top] > 0]
