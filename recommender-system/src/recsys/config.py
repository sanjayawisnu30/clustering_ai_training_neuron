"""Konfigurasi terpusat: lokasi file, nama komponen, dan hyperparameter.

Semua "angka ajaib" ada di sini supaya mudah diubah dan diuji.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

# recommender-system/ (src/recsys/config.py -> naik tiga tingkat)
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Urutan komponen hybrid. Bobot selalu diberikan dalam urutan ini.
COMPONENTS: tuple[str, ...] = ("popularity", "content", "user_cf", "item_cf")
COMPONENT_LABELS: dict[str, str] = {
    "popularity": "Popularitas",
    "content": "Content-based",
    "user_cf": "User-based CF",
    "item_cf": "Item-based CF",
}

# Bobot dinyatakan sebagai bilangan bulat (satuan 1/WEIGHT_STEPS) yang berjumlah WEIGHT_STEPS.
WEIGHT_STEPS = 5


@dataclass(frozen=True)
class Paths:
    """Lokasi file project."""

    root: Path = PROJECT_ROOT

    @property
    def dataset_dir(self) -> Path:
        return self.root / "dataset"

    @property
    def artifact_dir(self) -> Path:
        return self.root / "artifacts"

    @property
    def user_csv(self) -> Path:
        return self.dataset_dir / "steam-200k.csv"

    @property
    def catalog_csv(self) -> Path:
        return self.dataset_dir / "steam.csv"

    @property
    def description_csv(self) -> Path:
        return self.dataset_dir / "steam_description_data.csv"

    @property
    def artifact_file(self) -> Path:
        return self.artifact_dir / "hybrid_artifacts.pkl"

    @property
    def tuning_file(self) -> Path:
        return self.artifact_dir / "tuning.json"


@dataclass(frozen=True)
class EvalConfig:
    """Pengaturan evaluasi offline."""

    k: int = 10  # K utama untuk Precision/Recall/HitRate/NDCG
    report_ks: tuple[int, ...] = (5, 10)
    min_games: int = 3  # minimal game per user agar bisa di-split
    test_frac: float = 0.2  # porsi game yang disembunyikan per user
    seed: int = 42
    n_bootstrap: int = 1000
    min_coverage: float = 0.20  # batas coverage untuk "hybrid seimbang"


@dataclass(frozen=True)
class ModelConfig:
    """Hyperparameter model."""

    neighbor_grid: tuple[int, ...] = (5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000)
    # Hasil tuning, urutan COMPONENTS: popularitas, content, user_cf, item_cf
    default_weights: tuple[int, ...] = (1, 1, 1, 2)
    default_neighbors: int = 5000
    default_hours: float = 10.0  # jam main dianggap sama untuk game favorit user baru
