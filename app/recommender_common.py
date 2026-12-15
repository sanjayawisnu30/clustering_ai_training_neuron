"""Bagian bersama halaman-halaman modul recommender (pemuatan model, lokasi file, warna).

Mengimpor modul ini juga menambahkan ``recommender-system/src`` ke ``sys.path`` sehingga paket
``recsys`` bisa dipakai tanpa ``pip install -e recommender-system``.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "recommender-system" / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import numpy as np
import pandas as pd
import streamlit as st

from recsys.artifacts import load_recommender
from recsys.config import COMPONENTS, Paths
from recsys.pipeline import build_and_save
from recsys.service import Recommender

BLUE, ORANGE = "#2a78d6", "#eb6834"

# Warna tetap per komponen (urutan palet kategorikal: biru, oranye, aqua, kuning)
COMPONENT_COLORS: dict[str, str] = dict(
    zip(COMPONENTS, ("#2a78d6", "#eb6834", "#1baf7a", "#eda100"), strict=True)
)

MIN_HISTORY_FOR_DEFAULT_USER = 5


def get_paths() -> Paths:
    """Lokasi file; bisa diganti lewat RECSYS_ROOT."""
    root = os.environ.get("RECSYS_ROOT")
    return Paths(root=Path(root)) if root else Paths()


@st.cache_resource(show_spinner="Memuat model...")
def load_model(path: str, mtime: float) -> Recommender:
    """Muat artifact; ``mtime`` membuat cache otomatis diperbarui setelah build ulang."""
    return load_recommender(Path(path))


def rebuild_artifact(paths: Paths) -> None:
    """Bangun ulang artifact dari dataset lalu muat ulang halaman."""
    try:
        with st.spinner("Membangun artifact dari dataset..."):
            build_and_save(paths)
    except FileNotFoundError as err:
        st.error(f"Dataset tidak ditemukan: {err}")
        return
    load_model.clear()
    st.rerun()


def ensure_model(paths: Paths) -> Recommender:
    """Muat recommender; bila belum ada atau formatnya salah, tampilkan cara memperbaikinya."""
    artifact = paths.artifact_file
    if not artifact.exists():
        st.warning(
            f"Artifact belum ada di `{artifact}`. Bangun dahulu dari dataset "
            "(atau jalankan `recsys build`)."
        )
        if st.button("Bangun artifact sekarang", type="primary"):
            rebuild_artifact(paths)
        st.stop()
    try:
        return load_model(str(artifact), artifact.stat().st_mtime)
    except ValueError as err:
        st.error(str(err))
        if st.button("Bangun ulang artifact", type="primary"):
            rebuild_artifact(paths)
        st.stop()


def default_user(rec: Recommender) -> int:
    """User contoh: yang pertama dengan riwayat cukup agar hasilnya informatif."""
    counts = np.diff(rec.interactions.indptr)
    candidates = np.flatnonzero(counts >= MIN_HISTORY_FOR_DEFAULT_USER)
    return int(rec.user_ids[candidates[0] if candidates.size else 0])


def show_recommendations(frame: pd.DataFrame) -> None:
    """Tabel rekomendasi; kolom opsional hanya ditampilkan bila ada."""
    if frame.empty:
        st.info("Tidak ada rekomendasi yang bisa ditampilkan.")
        return
    config = {
        "name": st.column_config.TextColumn("Game"),
        "genres": st.column_config.TextColumn("Genre"),
        "price": st.column_config.NumberColumn("Harga", format="$%.2f"),
        "skor": st.column_config.ProgressColumn(
            "Skor", min_value=0.0, max_value=float(max(frame["skor"].max(), 1e-9)), format="%.3f"
        ),
        "dorongan_utama": st.column_config.TextColumn(
            "Dorongan utama", help="Komponen yang paling banyak menyumbang skor game ini"
        ),
    }
    st.dataframe(
        frame,
        hide_index=True,
        width="stretch",
        column_config={k: v for k, v in config.items() if k in frame.columns},
    )
