"""Bagian bersama halaman modul clustering (pemuatan model, lokasi file, warna).

Mengimpor modul ini juga menambahkan ``clustering-epl/src`` ke ``sys.path`` sehingga paket
``eplcluster`` bisa dipakai tanpa ``pip install -e clustering-epl``.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "clustering-epl" / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import streamlit as st

from eplcluster.artifacts import load_model
from eplcluster.config import Paths
from eplcluster.pipeline import build_and_save
from eplcluster.service import ClusterModel

# Palet kategorikal tetap per nomor cluster (maksimal 8 cluster)
CLUSTER_COLORS: tuple[str, ...] = (
    "#2a78d6",
    "#eb6834",
    "#1baf7a",
    "#eda100",
    "#9b59b6",
    "#e84393",
    "#7f8c8d",
    "#34495e",
)
POSITION_COLORS: dict[str, str] = {
    "Defender": "#2a78d6",
    "Midfielder": "#1baf7a",
    "Forward": "#eb6834",
}
BLUE, ORANGE = "#2a78d6", "#eb6834"


def get_paths() -> Paths:
    """Lokasi file; bisa diganti lewat EPLCLUSTER_ROOT."""
    root = os.environ.get("EPLCLUSTER_ROOT")
    return Paths(root=Path(root)) if root else Paths()


@st.cache_resource(show_spinner="Memuat model...")
def load_cached_model(path: str, mtime: float) -> ClusterModel:
    """Muat artifact; ``mtime`` membuat cache otomatis diperbarui setelah build ulang."""
    return load_model(Path(path))


def rebuild_artifact(paths: Paths) -> None:
    """Latih ulang dari dataset lalu muat ulang halaman."""
    try:
        with st.spinner("Melatih model dari dataset..."):
            build_and_save(paths)
    except FileNotFoundError as err:
        st.error(f"Dataset tidak ditemukan: {err}")
        return
    load_cached_model.clear()
    st.rerun()


def ensure_model(paths: Paths) -> ClusterModel:
    """Muat model; bila belum ada atau formatnya salah, tampilkan cara memperbaikinya."""
    artifact = paths.artifact_file
    if not artifact.exists():
        st.warning(
            f"Artifact belum ada di `{artifact}`. Latih dahulu dari dataset "
            "(atau jalankan `eplcluster build`)."
        )
        if st.button("Latih model sekarang", type="primary"):
            rebuild_artifact(paths)
        st.stop()
    try:
        return load_cached_model(str(artifact), artifact.stat().st_mtime)
    except ValueError as err:
        st.error(str(err))
        if st.button("Latih ulang model", type="primary"):
            rebuild_artifact(paths)
        st.stop()
