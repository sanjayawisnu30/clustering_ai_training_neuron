"""Konfigurasi terpusat: lokasi file, nama kolom, dan hyperparameter.

Semua "angka ajaib" ada di sini supaya mudah diubah dan diuji.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

# clustering-epl/ (src/eplcluster/config.py -> naik tiga tingkat)
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_FILE = "epl-2020-09-24.csv"

# Kolom yang dibuang: identitas klub/kebangsaan dan statistik khusus kiper atau hasil tim.
DROP_COLUMNS: tuple[str, ...] = (
    "Jersey Number", "Club", "Nationality", "Wins", "Losses", "Hit woodwork",
    "Big chances missed", "Clean sheets", "Goals conceded", "Blocked shots",
    "Clearances off line", "Recoveries", "Successful 50/50s", "Own goals",
    "Errors leading to goal", "Saves", "Penalties saved", "Punches", "High Claims",
    "Catches", "Sweeper clearances", "Throw outs", "Goal Kicks",
)  # fmt: skip

# Tidak dicatat untuk bek (kosong ~99%), dan "Goals per match" rusak pada sebagian pemain.
SHOT_COLUMNS: tuple[str, ...] = (
    "Shots", "Shots on target", "Shooting accuracy %", "Penalties scored",
    "Freekicks scored", "Goals per match",
)  # fmt: skip

# Statistik lanjutan yang hilang untuk sekelompok pemain aktif: diimputasi median.
ADVANCED_STATS: tuple[str, ...] = (
    "Tackle success %", "Duels won", "Duels lost", "Aerial battles won",
    "Aerial battles lost", "Through balls", "Accurate long balls", "Cross accuracy %",
)  # fmt: skip

PERCENT_COLUMNS: tuple[str, ...] = ("Shooting accuracy %", "Tackle success %", "Cross accuracy %")

# Menggambarkan profil karier, bukan gaya bermain: tidak dipakai sebagai fitur.
NOT_STYLE_COLUMNS: tuple[str, ...] = ("Age", "Appearances", "Passes per match")

# Kolom yang tidak boleh menjadi fitur (kebocoran identitas/posisi).
FORBIDDEN_FEATURES: tuple[str, ...] = ("Name", "Position")

REQUIRED_COLUMNS: tuple[str, ...] = ("Name", "Position", "Age", "Appearances")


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
    def players_csv(self) -> Path:
        return self.dataset_dir / DATASET_FILE

    @property
    def artifact_file(self) -> Path:
        return self.artifact_dir / "cluster_artifacts.pkl"

    @property
    def clusters_csv(self) -> Path:
        return self.artifact_dir / "epl_clusters.csv"

    @property
    def summary_csv(self) -> Path:
        return self.artifact_dir / "epl_cluster_summary.csv"


@dataclass(frozen=True)
class ModelConfig:
    """Hyperparameter pipeline clustering."""

    min_appearances: int = 5  # pemain dengan laga lebih sedikit terlalu noisy
    corr_threshold: float = 0.90  # buang fitur redundan di atas |korelasi| ini
    clip_value: float = 3.0  # potong hasil PowerTransformer di +-clip_value
    variance_target: float = 0.80  # PCA: komponen sampai variance kumulatif ini
    k_min: int = 5  # kandidat k: lebih banyak dari jumlah posisi
    k_max: int = 8
    k_eval_min: int = 2  # rentang evaluasi metrik
    k_eval_max: int = 10
    n_init: int = 20
    n_seeds: int = 10  # jumlah inisialisasi acak untuk uji stabilitas
    seed: int = 0
    use_advanced_stats: bool = (
        True  # False: buang statistik lanjutan (data kosong untuk banyak pemain)
    )
    soft_threshold: float = 0.60  # pemain "hibrida" bila probabilitas tertinggi di bawah ini
    min_cluster_players: int = 30  # per-posisi: minimal pemain agar posisi di-cluster

    @property
    def eval_ks(self) -> list[int]:
        return list(range(self.k_eval_min, self.k_eval_max + 1))
