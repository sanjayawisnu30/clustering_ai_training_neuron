"""Rekayasa fitur: statistik per penampilan dan seleksi fitur redundan."""

from __future__ import annotations

import numpy as np
import pandas as pd

from eplcluster.config import ADVANCED_STATS, FORBIDDEN_FEATURES, NOT_STYLE_COLUMNS

PER_MATCH_SUFFIX = " /laga"


def build_features(
    players: pd.DataFrame, min_appearances: int, *, use_advanced_stats: bool = True
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Saring pemain dengan penampilan cukup, lalu ubah fitur total menjadi per penampilan.

    Mengembalikan ``(pemain, fitur)``; keduanya sejajar baris-per-baris (index 0..n-1).
    Fitur persentase sudah berupa rasio sehingga dibiarkan. ``Age`` dan ``Appearances`` tidak
    dipakai karena menggambarkan karier, bukan gaya bermain. ``use_advanced_stats=False``
    membuang statistik lanjutan (duel, udara, through ball, dst.) yang kosong untuk banyak pemain.
    """
    df_model = players[players["Appearances"] >= min_appearances].reset_index(drop=True)
    if not use_advanced_stats:
        df_model = df_model.drop(columns=[c for c in ADVANCED_STATS if c in df_model.columns])
    rate_cols = [c for c in df_model.columns if c.endswith("%")]
    not_style = set(rate_cols) | set(NOT_STYLE_COLUMNS)
    count_cols = [c for c in df_model.select_dtypes("number").columns if c not in not_style]

    x_all = df_model[count_cols].div(df_model["Appearances"], axis=0).add_suffix(PER_MATCH_SUFFIX)
    x_all[rate_cols] = df_model[rate_cols]
    assert_no_leakage(x_all)
    return df_model, x_all


def assert_no_leakage(features: pd.DataFrame) -> None:
    """Pastikan ``Position``/``Name`` tidak ikut menjadi fitur clustering."""
    leaked = [c for c in features.columns if any(f in c for f in FORBIDDEN_FEATURES)]
    if leaked:
        raise ValueError(f"fitur tidak boleh memuat identitas/posisi: {leaked}")


def prune_correlated(data: pd.DataFrame, threshold: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Buang fitur redundan.

    Selama masih ada pasangan dengan |korelasi| di atas ``threshold``, salah satu dari pasangan
    tertinggi dibuang: yang rata-rata korelasinya dengan fitur lain lebih besar.
    Mengembalikan ``(data_terpilih, log)``.
    """
    data = data.copy()
    log: list[dict[str, object]] = []
    while data.shape[1] > 1:
        # copy=True: pandas dengan copy-on-write membuat .values read-only
        corr = data.corr().abs().to_numpy(copy=True)
        np.fill_diagonal(corr, 0)
        i, j = np.unravel_index(np.argmax(corr), corr.shape)
        top = corr[i, j]
        if not top > threshold:  # juga menangkap NaN
            break
        drop_idx = i if corr[i].mean() > corr[j].mean() else j
        log.append(
            {
                "fitur_1": data.columns[i],
                "fitur_2": data.columns[j],
                "korelasi": round(float(top), 3),
                "dibuang": data.columns[drop_idx],
            }
        )
        data = data.drop(columns=data.columns[drop_idx])
    return data, pd.DataFrame(log, columns=["fitur_1", "fitur_2", "korelasi", "dibuang"])
