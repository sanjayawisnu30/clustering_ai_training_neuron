"""Evaluasi offline: split train/test per user, metrik, tuning, dan laporan.

Matriks yang dipakai model dibangun hanya dari data train (tanpa kebocoran), dan game yang sudah
ada di train tidak boleh direkomendasikan.
"""

from __future__ import annotations

import itertools
import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from recsys.config import (
    COMPONENT_LABELS,
    COMPONENTS,
    WEIGHT_STEPS,
    EvalConfig,
    ModelConfig,
)
from recsys.data import interaction_matrix
from recsys.hybrid import blend, normalize_scores, rank_top_n
from recsys.models import user_cf_scores
from recsys.pipeline import PreparedData
from recsys.service import Recommender

logger = logging.getLogger(__name__)

METRICS = ("Precision", "Recall", "HitRate", "NDCG")
NDCG_COL = METRICS.index("NDCG")


# ---------------------------------------------------------------------------- split
@dataclass(frozen=True)
class Split:
    """Hasil pemisahan train/test per user."""

    train: csr_matrix
    test_sets: dict[int, set[int]]  # baris user -> himpunan indeks game yang disembunyikan
    eligible: np.ndarray  # baris user yang dievaluasi
    val_pos: np.ndarray  # posisi (di ``eligible``) untuk validation
    test_pos: np.ndarray  # posisi (di ``eligible``) untuk test


def make_split(inter: pd.DataFrame, n_users: int, n_items: int, cfg: EvalConfig) -> Split:
    """Sembunyikan ``test_frac`` game tiap user eval (minimal 1), lalu bagi user val/test."""
    rng = np.random.default_rng(cfg.seed)
    counts = inter.groupby("u").size()
    eligible = counts[counts >= cfg.min_games].index.to_numpy()
    groups = inter.groupby("u").indices
    test_mask = np.zeros(len(inter), dtype=bool)
    for u in eligible:
        pos = groups[u]
        n_test = max(1, round(cfg.test_frac * len(pos)))
        test_mask[rng.choice(pos, size=n_test, replace=False)] = True

    train_df, test_df = inter[~test_mask], inter[test_mask]
    train = interaction_matrix(train_df, n_users, n_items)
    test_sets = test_df.groupby("u")["item"].apply(set).to_dict()

    perm = rng.permutation(len(eligible))
    half = len(perm) // 2
    return Split(
        train=train,
        test_sets={int(u): s for u, s in test_sets.items()},
        eligible=eligible,
        val_pos=np.sort(perm[:half]),
        test_pos=np.sort(perm[half:]),
    )


# --------------------------------------------------------------------------- metrik
def user_metrics(ranked: Sequence[int], test_set: set[int], k: int) -> tuple[float, ...]:
    """Precision, Recall, HitRate, NDCG @k untuk satu user."""
    top = list(ranked[:k])
    rel = np.zeros(k)
    rel[: len(top)] = [i in test_set for i in top]
    hits = rel.sum()
    dcg = (rel / np.log2(np.arange(2, k + 2))).sum()
    ideal = (1 / np.log2(np.arange(2, min(len(test_set), k) + 2))).sum()
    return hits / k, hits / len(test_set), float(hits > 0), dcg / ideal


def evaluate_rankings(
    rankings: Sequence[np.ndarray], test_sets: Sequence[set[int]], k: int
) -> np.ndarray:
    """Matriks (n_user, 4) metrik per user, kolom mengikuti ``METRICS``."""
    return np.array([user_metrics(r, t, k) for r, t in zip(rankings, test_sets, strict=True)])


def bootstrap_ci(values: np.ndarray, n_boot: int = 1000, seed: int = 0) -> tuple[float, float]:
    """Rata-rata dan setengah lebar selang kepercayaan 95% (bootstrap antar user)."""
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), (n_boot, len(values)))].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(values.mean()), float((high - low) / 2)


def catalog_coverage(rankings: Sequence[np.ndarray], k: int, n_items: int) -> float:
    """Persentase katalog yang pernah muncul di top-k seluruh user."""
    seen: set[int] = set()
    for r in rankings:
        seen.update(int(i) for i in r[:k])
    return len(seen) / n_items


def rank_rows(scores: np.ndarray, n: int) -> list[np.ndarray]:
    """Top-n per baris; skor <= 0 (termasuk game yang sudah dimainkan) tidak direkomendasikan."""
    return [rank_top_n(row, n) for row in scores]


def weight_grid(
    n_components: int = len(COMPONENTS), steps: int = WEIGHT_STEPS
) -> list[tuple[int, ...]]:
    """Semua kombinasi bobot bulat non-negatif yang berjumlah ``steps``."""
    return [w for w in itertools.product(range(steps + 1), repeat=n_components) if sum(w) == steps]


# ----------------------------------------------------------------------- hasil
@dataclass
class EvaluationResult:
    """Ringkasan satu kali evaluasi dan tuning."""

    n_eval_users: int
    n_val: int
    n_test: int
    neighbor_curve: dict[int, float]
    best_neighbors: int
    weights_accurate: tuple[int, ...]
    weights_balanced: tuple[int, ...]
    val_ndcg: float
    val_coverage: float
    grid: pd.DataFrame
    report: pd.DataFrame
    per_user: dict[tuple[str, int], np.ndarray] = field(repr=False, default_factory=dict)

    def tuning_dict(self) -> dict[str, Any]:
        """Parameter yang dipakai saat membangun artifact."""
        return {
            "weights": list(self.weights_balanced),
            "neighbors": self.best_neighbors,
            "weights_accurate": list(self.weights_accurate),
            "val_ndcg": round(self.val_ndcg, 4),
            "val_coverage": round(self.val_coverage, 4),
            "components": list(COMPONENTS),
        }


def run_evaluation(
    data: PreparedData,
    eval_cfg: EvalConfig | None = None,
    model_cfg: ModelConfig | None = None,
) -> EvaluationResult:
    """Split, tuning jumlah tetangga dan bobot pada validation, lalu laporan pada test."""
    eval_cfg = eval_cfg or EvalConfig()
    model_cfg = model_cfg or ModelConfig()
    k_main = eval_cfg.k

    split = make_split(data.interactions, data.n_users, data.n_items, eval_cfg)
    recommender = Recommender(
        split.train,
        data.user_ids,
        data.items,
        data.content_sim,
        weights=model_cfg.default_weights,
        neighbors=model_cfg.default_neighbors,
    )
    played = split.train[split.eligible].toarray()
    played_mask = played > 0
    test_sets = [split.test_sets[int(u)] for u in split.eligible]
    val_sets = [test_sets[p] for p in split.val_pos]
    logger.info(
        "User eval: %d (val %d, test %d)",
        len(split.eligible),
        len(split.val_pos),
        len(split.test_pos),
    )

    # 1) jumlah tetangga terbaik untuk user-based CF (pada validation)
    val_queries = csr_matrix(played[split.val_pos])
    val_self = split.eligible[split.val_pos]
    curve: dict[int, float] = {}
    for k in model_cfg.neighbor_grid:
        raw = user_cf_scores(val_queries, split.train, k, val_self)
        scores = normalize_scores(raw, played_mask[split.val_pos])
        ranked = rank_rows(scores, k_main)
        curve[k] = float(evaluate_rankings(ranked, val_sets, k_main)[:, NDCG_COL].mean())
        logger.info("k=%d  NDCG@%d val=%.4f", k, k_main, curve[k])
    best_neighbors = max(curve, key=lambda key: curve[key])

    # 2) skor komponen untuk seluruh user eval, lalu tuning bobot pada validation
    comps = recommender.component_scores(played, split.eligible, neighbors=best_neighbors)
    val_comps = {name: arr[split.val_pos] for name, arr in comps.items()}
    rows = []
    for w in weight_grid():
        ranked = rank_rows(blend(val_comps, w), k_main)
        rows.append(
            {
                "weights": w,
                "ndcg": float(evaluate_rankings(ranked, val_sets, k_main)[:, NDCG_COL].mean()),
                "coverage": catalog_coverage(ranked, k_main, data.n_items),
            }
        )
    grid = pd.DataFrame(rows)
    best_acc = grid.loc[grid["ndcg"].idxmax()]
    eligible_cov = grid[grid["coverage"] >= eval_cfg.min_coverage]
    best_bal = eligible_cov.loc[eligible_cov["ndcg"].idxmax()] if len(eligible_cov) else best_acc

    # 3) laporan pada data test
    test_comps = {name: arr[split.test_pos] for name, arr in comps.items()}
    test_sets_t = [test_sets[p] for p in split.test_pos]
    models = {COMPONENT_LABELS[name]: test_comps[name] for name in COMPONENTS}
    models["Hybrid"] = blend(test_comps, best_bal["weights"])
    report_rows: dict[str, dict[str, float]] = {}
    per_user: dict[tuple[str, int], np.ndarray] = {}
    for label, scores in models.items():
        ranked_all = rank_rows(scores, max(eval_cfg.report_ks))
        row: dict[str, float] = {}
        for k in eval_cfg.report_ks:
            ranked = [r[:k] for r in ranked_all]
            metrics = evaluate_rankings(ranked, test_sets_t, k)
            per_user[(label, k)] = metrics
            for j, name in enumerate(METRICS):
                mean, half = bootstrap_ci(metrics[:, j], eval_cfg.n_bootstrap)
                row[f"{name}@{k}"] = mean
                row[f"{name}@{k}_ci"] = half
            row[f"Coverage@{k}"] = catalog_coverage(ranked, k, data.n_items)
        report_rows[label] = row

    return EvaluationResult(
        n_eval_users=len(split.eligible),
        n_val=len(split.val_pos),
        n_test=len(split.test_pos),
        neighbor_curve=curve,
        best_neighbors=best_neighbors,
        weights_accurate=tuple(int(x) for x in best_acc["weights"]),
        weights_balanced=tuple(int(x) for x in best_bal["weights"]),
        val_ndcg=float(best_bal["ndcg"]),
        val_coverage=float(best_bal["coverage"]),
        grid=grid,
        report=pd.DataFrame(report_rows).T,
        per_user=per_user,
    )
