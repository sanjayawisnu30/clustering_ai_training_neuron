"""Uji regresi pada dataset asli: paket harus mereproduksi angka yang dicatat di notebook.

Lambat (sekitar setengah menit) dan otomatis dilewati bila dataset tidak ada.
Jalankan tanpa uji ini dengan: pytest -m "not slow"
"""

from __future__ import annotations

import pytest

from recsys.config import Paths
from recsys.evaluation import EvaluationResult, run_evaluation
from recsys.pipeline import prepare_data

PATHS = Paths()
pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(not PATHS.user_csv.exists(), reason="dataset tidak tersedia"),
]


@pytest.fixture(scope="module")
def result() -> EvaluationResult:
    return run_evaluation(prepare_data(PATHS))


def test_split_sizes_match_notebook(result: EvaluationResult) -> None:
    assert (result.n_eval_users, result.n_val, result.n_test) == (3009, 1504, 1505)


def test_tuning_matches_notebook(result: EvaluationResult) -> None:
    assert result.best_neighbors == 5000
    assert result.weights_balanced == (1, 1, 1, 2)
    assert result.val_ndcg == pytest.approx(0.2706, abs=3e-3)


def test_hybrid_beats_every_component_on_test(result: EvaluationResult) -> None:
    report = result.report
    hybrid = report.loc["Hybrid"]
    assert hybrid["HitRate@10"] == pytest.approx(0.5834, abs=0.01)
    assert hybrid["NDCG@10"] == pytest.approx(0.2818, abs=0.01)
    others = report.drop(index="Hybrid")
    assert (hybrid["NDCG@10"] > others["NDCG@10"]).all()
    assert hybrid["Coverage@10"] > 0.2
