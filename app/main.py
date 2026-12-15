"""Entrypoint hub ML.

Jalankan dari root project::

    streamlit run app/main.py

Setiap modul ML adalah satu atau beberapa halaman di ``app/app_pages/`` yang didaftarkan di
``hub.MODULES``; navigasi dikelompokkan per modul.

Catatan: folder halaman sengaja bernama ``app_pages`` (bukan ``pages``). Folder ``pages/``
memicu deteksi halaman otomatis Streamlit sehingga membuka URL halaman langsung dapat
melewati file ini (menu dan tata letak menjadi salah).
"""

from __future__ import annotations

import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(APP_DIR))  # agar `hub` dan `dev_reload` bisa diimpor

import streamlit as st

from dev_reload import ReloadGuard
from hub import MODULES

# Paket modul ML yang dipakai halaman (di luar folder yang dipantau Streamlit)
PACKAGE_SRC_DIRS = [
    APP_DIR.parent / "recommender-system" / "src",
    APP_DIR.parent / "clustering-epl" / "src",
    APP_DIR.parent / "bitcoin-lstm" / "src",
]


@st.cache_resource
def reload_guard() -> ReloadGuard:
    return ReloadGuard(
        watch_roots=PACKAGE_SRC_DIRS,
        purge_roots=[*PACKAGE_SRC_DIRS, APP_DIR],
        keep=("dev_reload",),
    )


def refresh_stale_modules() -> None:
    """Bila kode paket berubah sejak dimuat, buang modul lama dan cache berbasis kelas lama."""
    if reload_guard().check():
        st.cache_resource.clear()
        st.cache_data.clear()


def main() -> None:
    st.set_page_config(page_title="ML Lab", layout="wide")
    refresh_stale_modules()
    navigation: dict[str, list[st.Page]] = {
        "ML Lab": [st.Page("app_pages/home.py", title="Beranda", default=True)]
    }
    for module in MODULES:
        navigation[module.title] = [
            st.Page(page.file, title=page.title, url_path=page.key) for page in module.pages
        ]
    st.navigation(navigation).run()


main()
