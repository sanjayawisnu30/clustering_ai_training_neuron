"""Bagian bersama halaman modul Bitcoin LSTM (pemuatan laporan, lokasi file, warna).

Mengimpor modul ini juga menambahkan ``bitcoin-lstm/src`` ke ``sys.path`` sehingga paket
``btclstm`` bisa dipakai tanpa ``pip install -e bitcoin-lstm``.

Halaman hanya memuat ``BtcReport`` dari artifact (tanpa TensorFlow). TensorFlow baru diimpor saat
tombol "Latih ulang" ditekan.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "bitcoin-lstm" / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import streamlit as st

from btclstm.artifacts import load_report
from btclstm.config import ModelConfig, Paths
from btclstm.service import BtcReport

BLUE, ORANGE, GREEN, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#7f8c8d"


def get_paths() -> Paths:
    """Lokasi file; bisa diganti lewat BTCLSTM_ROOT."""
    root = os.environ.get("BTCLSTM_ROOT")
    return Paths(root=Path(root)) if root else Paths()


@st.cache_resource(show_spinner="Memuat laporan...")
def load_cached_report(path: str, mtime: float) -> BtcReport:
    """Muat artifact; ``mtime`` membuat cache otomatis diperbarui setelah build ulang."""
    return load_report(Path(path))


def rebuild_artifact(paths: Paths, *, quick: bool = True) -> None:
    """Latih ulang dari dataset (walk-forward + ensemble akhir) lalu muat ulang halaman.

    Mode cepat memakai sedikit epoch dan seed (beberapa menit) dan hanya cocok untuk demo; hasil
    akhir sebaiknya dibangun lewat ``btclstm build`` di terminal.
    """
    from btclstm.pipeline import build_and_save  # memuat TensorFlow

    cfg = ModelConfig().quick() if quick else ModelConfig()
    try:
        with st.status("Melatih model...", expanded=True) as status:
            build_and_save(paths, cfg, progress=status.write)
            status.update(label="Selesai", state="complete")
    except FileNotFoundError as err:
        st.error(f"Dataset tidak ditemukan: {err}")
        return
    except ValueError as err:
        st.error(str(err))
        return
    load_cached_report.clear()
    st.rerun()


def build_controls(paths: Paths, key: str) -> None:
    """Pilihan mode dan tombol untuk membangun (ulang) artifact."""
    mode = st.radio(
        "Mode",
        ["Cepat (beberapa menit, untuk demo)", "Penuh (puluhan menit)"],
        key=f"{key}_mode",
    )
    if st.button("Latih model", key=f"{key}_button", type="primary"):
        rebuild_artifact(paths, quick=mode.startswith("Cepat"))
    st.caption(
        "Untuk hasil akhir, jalankan `btclstm tune` lalu `btclstm build` di terminal "
        "(lihat README bitcoin-lstm)."
    )


def ensure_report(paths: Paths) -> BtcReport:
    """Muat laporan; bila belum ada atau formatnya salah, tampilkan cara memperbaikinya."""
    artifact = paths.report_file
    if not artifact.exists():
        st.warning(
            f"Artifact belum ada di `{artifact}`. Latih dahulu dari dataset "
            "(atau jalankan `btclstm build`)."
        )
        build_controls(paths, "first")
        st.stop()
    try:
        return load_cached_report(str(artifact), artifact.stat().st_mtime)
    except ValueError as err:
        st.error(str(err))
        build_controls(paths, "legacy")
        st.stop()
