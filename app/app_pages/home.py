"""Beranda hub: daftar modul ML yang tersedia."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # agar `hub` bisa diimpor

import streamlit as st

from hub import MODULES


def render() -> None:
    st.title("ML Lab")
    st.write(
        "Kumpulan modul machine learning dari pelatihan. Pilih modul di menu samping atau di "
        "bawah ini."
    )
    columns = st.columns(2)
    for i, module in enumerate(MODULES):
        with columns[i % 2], st.container(border=True):
            st.subheader(module.title)
            st.write(module.description)
            for page in module.pages:
                st.page_link(page.file, label=page.title)
    st.caption(f"{len(MODULES)} modul tersedia.")


render()
