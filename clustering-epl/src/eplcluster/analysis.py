"""Analisis lanjutan: sensitivitas keputusan, dampak imputasi, dan clustering per posisi."""

from __future__ import annotations

import logging
from dataclasses import dataclass, fields, replace
from typing import Any

import pandas as pd
from sklearn.metrics import adjusted_rand_score, silhouette_score

from eplcluster.config import ModelConfig
from eplcluster.data import clean_players
from eplcluster.model import FitResult, fit_clustering
from eplcluster.service import ClusterModel

logger = logging.getLogger(__name__)

# Variasi satu parameter pada satu waktu terhadap konfigurasi dasar.
DEFAULT_GRID: dict[str, tuple[Any, ...]] = {
    "min_appearances": (3, 10),
    "corr_threshold": (0.85, 0.95),
    "variance_target": (0.70, 0.90),
    "seed": (1, 2),
    "use_advanced_stats": (False,),
}


def labels_by_name(fit: FitResult) -> pd.Series:
    """Label cluster berindeks nama pemain (nama ganda: diambil yang pertama)."""
    series = pd.Series(fit.labels, index=fit.players["Name"].to_numpy())
    return series[~series.index.duplicated()]


def agreement(a: pd.Series, b: pd.Series) -> tuple[float, int]:
    """ARI antara dua pengelompokan pada pemain yang ada di keduanya, beserta jumlahnya."""
    common = a.index.intersection(b.index)
    if len(common) < 2:
        return float("nan"), len(common)
    return float(adjusted_rand_score(a.loc[common], b.loc[common])), len(common)


def _silhouette(fit: FitResult) -> float:
    return float(silhouette_score(fit.z, fit.labels))


def sensitivity_analysis(
    players: pd.DataFrame,
    cfg: ModelConfig | None = None,
    grid: dict[str, tuple[Any, ...]] | None = None,
    base: FitResult | None = None,
) -> pd.DataFrame:
    """Seberapa kuat hasil terhadap pilihan kita (batas laga, ambang korelasi, variance, seed).

    Tiap variasi dijalankan dua kali: dengan k dipilih ulang otomatis, dan dengan k dasar
    dipaksa tetap. ``ari_k_tetap`` mengukur perubahan pengelompokan itu sendiri;
    ``ari_k_otomatis`` ikut menangkap perubahan jumlah cluster. ARI dihitung pada pemain yang
    ada di kedua pengelompokan (``n_bersama``); 1 = identik, 0 = setara acak.
    """
    cfg = cfg or ModelConfig()
    grid = DEFAULT_GRID if grid is None else grid
    valid = {f.name for f in fields(ModelConfig)}
    unknown = set(grid) - valid
    if unknown:
        raise ValueError(f"parameter tidak dikenal: {sorted(unknown)}")

    base = base or fit_clustering(players, cfg)
    base_labels = labels_by_name(base)

    def row(param: str, value: Any, auto: FitResult, fixed: FitResult) -> dict[str, Any]:
        ari_fixed, n_common = agreement(base_labels, labels_by_name(fixed))
        ari_auto, _ = agreement(base_labels, labels_by_name(auto))
        return {
            "parameter": param,
            "nilai": str(value),
            "n_pemain": len(auto.players),
            "n_fitur": auto.features.shape[1],
            "n_pc": auto.n_components,
            "k_terpilih": auto.k,
            "silhouette": _silhouette(auto),
            "n_bersama": n_common,
            "ari_k_tetap": ari_fixed,
            "ari_k_otomatis": ari_auto,
        }

    rows = [row("baseline", "-", base, base)]
    for param, values in grid.items():
        for value in values:
            variant = replace(cfg, **{param: value})
            logger.info("sensitivitas: %s=%s", param, value)
            auto = fit_clustering(players, variant)
            fixed = auto if auto.k == base.k else fit_clustering(players, variant, k=base.k)
            rows.append(row(param, value, auto, fixed))
    return pd.DataFrame(rows)


@dataclass(frozen=True)
class ImputationComparison:
    """Perbandingan clustering dengan imputasi vs hanya pemain berdata lengkap."""

    n_modelled: int  # pemain dalam model dasar (dengan imputasi)
    n_imputed: int  # di antaranya yang statistik lanjutannya diimputasi
    n_complete: int  # pemain model complete-case
    k_base: int
    k_complete: int
    n_common: int
    ari_k_tetap: float
    ari_k_otomatis: float
    imputed_share: pd.Series  # porsi pemain terimputasi per cluster (model dasar)

    def as_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "nilai": {
                    "pemain model dasar": self.n_modelled,
                    "  di antaranya diimputasi": self.n_imputed,
                    "pemain complete-case": self.n_complete,
                    "k dasar": self.k_base,
                    "k complete-case (otomatis)": self.k_complete,
                    "pemain bersama": self.n_common,
                    "ARI (k dasar dipaksa)": round(self.ari_k_tetap, 3),
                    "ARI (k otomatis)": round(self.ari_k_otomatis, 3),
                }
            }
        )


def compare_imputation(
    raw: pd.DataFrame, cfg: ModelConfig | None = None, base: FitResult | None = None
) -> ImputationComparison:
    """Apakah imputasi median mengubah hasil? Bandingkan dengan model tanpa pemain terimputasi."""
    cfg = cfg or ModelConfig()
    full = clean_players(raw, impute=True)
    complete = clean_players(raw, impute=False)
    base = base or fit_clustering(full, cfg)
    auto = fit_clustering(complete, cfg)
    fixed = auto if auto.k == base.k else fit_clustering(complete, cfg, k=base.k)

    base_labels = labels_by_name(base)
    ari_fixed, n_common = agreement(base_labels, labels_by_name(fixed))
    ari_auto, _ = agreement(base_labels, labels_by_name(auto))

    imputed_names = set(full["Name"]) - set(complete["Name"])
    flagged = pd.Series(base.players["Name"].isin(imputed_names).to_numpy(), dtype=float)
    share = flagged.groupby(base.labels).mean().rename("porsi_terimputasi")
    share.index.name = "cluster"
    return ImputationComparison(
        n_modelled=len(base.players),
        n_imputed=int(flagged.sum()),
        n_complete=len(auto.players),
        k_base=base.k,
        k_complete=auto.k,
        n_common=n_common,
        ari_k_tetap=ari_fixed,
        ari_k_otomatis=ari_auto,
        imputed_share=share,
    )


def cluster_by_position(
    players: pd.DataFrame, cfg: ModelConfig | None = None, k_range: tuple[int, int] = (2, 5)
) -> dict[str, ClusterModel]:
    """Cluster tiap posisi sendiri-sendiri untuk menemukan sub-peran di dalam posisi.

    Posisi dengan pemain (setelah filter laga) kurang dari ``cfg.min_cluster_players`` dilewati.
    """
    cfg = cfg or ModelConfig()
    per_pos = replace(cfg, k_min=k_range[0], k_max=k_range[1], k_eval_max=k_range[1] + 1)
    eligible = players[players["Appearances"] >= cfg.min_appearances]["Position"].value_counts()
    models: dict[str, ClusterModel] = {}
    for position in sorted(eligible.index):
        if eligible[position] < cfg.min_cluster_players:
            logger.warning("posisi %s dilewati: hanya %d pemain", position, eligible[position])
            continue
        fit = fit_clustering(players, per_pos, positions=[position])
        models[position] = ClusterModel.from_fit(fit, per_pos, metadata={"position": position})
    return models
