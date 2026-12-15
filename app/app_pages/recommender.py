"""Halaman Recommender System untuk hub ML.

Halaman ini hanya memanggil paket ``recsys`` (folder ``recommender-system/``); tidak ada logika
model di sini, dan kolom yang ditampilkan mengikuti kolom yang ada di tabel item sehingga tidak
terikat pada dataset Steam.

Variabel lingkungan opsional:
    RECSYS_ROOT  folder berisi ``dataset/`` dan ``artifacts/`` (bawaan: recommender-system/)
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # agar `recommender_common` terimpor

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from flow_view import render_flow
from recommender_common import (
    BLUE,
    ORANGE,
    default_user,
    ensure_model,
    get_paths,
    rebuild_artifact,
    show_recommendations,
)
from recsys.config import COMPONENT_LABELS, COMPONENTS, EvalConfig, Paths
from recsys.evaluation import METRICS, EvaluationResult, run_evaluation
from recsys.pipeline import prepare_data, save_tuning
from recsys.service import Recommender


# --------------------------------------------------------------------------- infrastruktur
@st.cache_data(show_spinner=False)
def run_cached_evaluation(root: str) -> EvaluationResult:
    """Evaluasi penuh (sekitar setengah menit), di-cache selama sesi server."""
    return run_evaluation(prepare_data(Paths(root=Path(root))))


# ------------------------------------------------------------------------------ tampilan
def sidebar(rec: Recommender, paths: Paths) -> int:
    """Info model dan pengaturan bersama; mengembalikan jumlah rekomendasi."""
    with st.sidebar:
        st.header("Pengaturan")
        top_n = st.slider("Jumlah rekomendasi", min_value=3, max_value=30, value=10)
        st.divider()
        st.subheader("Model")
        col_a, col_b = st.columns(2)
        col_a.metric("User", f"{rec.n_users:,}".replace(",", "."))
        col_b.metric("Game", f"{rec.n_items:,}".replace(",", "."))
        total = sum(rec.weights)
        weights = pd.DataFrame(
            {
                "Komponen": [COMPONENT_LABELS[c] for c in COMPONENTS],
                "Bobot": [w / total for w in rec.weights],
            }
        )
        st.dataframe(
            weights,
            hide_index=True,
            width="stretch",
            column_config={"Bobot": st.column_config.NumberColumn(format="%.1f")},
        )
        st.caption(f"Tetangga user-based CF: {rec.neighbors}")
        created = rec.metadata.get("created_at")
        if created:
            st.caption(f"Artifact dibuat: {created}")
        with st.expander("Pengelolaan"):
            st.caption("Bangun ulang artifact dari dataset (memakai `tuning.json` bila ada).")
            if st.button("Bangun ulang artifact"):
                rebuild_artifact(paths)
    return top_n


def tab_user(rec: Recommender, top_n: int) -> None:
    """Rekomendasi untuk user yang ada di data."""
    st.subheader("Rekomendasi untuk user di data")
    if "user_id" not in st.session_state:
        st.session_state["user_id"] = default_user(rec)

    def pick_random() -> None:
        st.session_state["user_id"] = int(np.random.default_rng().choice(rec.user_ids))

    col_input, col_random = st.columns([3, 1], vertical_alignment="bottom")
    with col_input:
        user_id = int(
            st.number_input(
                "ID user",
                min_value=int(rec.user_ids.min()),
                max_value=int(rec.user_ids.max()),
                step=1,
                key="user_id",
            )
        )
    col_random.button("Acak user", on_click=pick_random, width="stretch")

    if not rec.has_user(user_id):
        st.warning(f"User {user_id} tidak ada di data. Pakai tab *User baru* untuk user baru.")
        return
    played = rec.played_games(user_id, top_n=8)
    st.markdown(
        f"**{rec.history_size(user_id)} game dimainkan.** Paling lama: " + ", ".join(played)
    )
    show_recommendations(rec.recommend(user_id, top_n))


def tab_new_user(rec: Recommender, top_n: int) -> None:
    """Rekomendasi untuk user baru dari daftar game favorit."""
    st.subheader("User baru: pilih game favorit")
    chosen = st.multiselect(
        "Game yang kamu suka",
        options=sorted(set(rec.known_games())),
        placeholder="Ketik untuk mencari game...",
    )
    hours = st.slider(
        "Perkiraan jam main per game",
        min_value=1,
        max_value=500,
        value=10,
        help="Dianggap sama untuk semua game yang dipilih.",
    )
    if not chosen:
        st.info("Belum ada game dipilih, jadi yang tampil adalah game paling populer.")
    show_recommendations(rec.recommend_from_games(chosen, top_n, hours))


# ----------------------------------------------------------------------------- evaluasi
def metric_bars(report: pd.DataFrame, metric: str, k: int) -> alt.Chart:
    """Batang metrik per model dengan selang kepercayaan 95%."""
    frame = pd.DataFrame(
        {
            "model": report.index,
            "mean": report[f"{metric}@{k}"].to_numpy(),
            "ci": report[f"{metric}@{k}_ci"].to_numpy(),
        }
    )
    frame["low"] = (frame["mean"] - frame["ci"]).clip(lower=0)
    frame["high"] = frame["mean"] + frame["ci"]
    color = alt.condition(alt.datum.model == "Hybrid", alt.value(ORANGE), alt.value(BLUE))
    base = alt.Chart(frame).encode(y=alt.Y("model:N", sort=list(report.index), title=None))
    bars = base.mark_bar(size=18).encode(
        x=alt.X("mean:Q", title=f"{metric}@{k}"),
        color=color,
        tooltip=["model", alt.Tooltip("mean:Q", format=".4f"), alt.Tooltip("ci:Q", format=".4f")],
    )
    whiskers = base.mark_rule(color="gray").encode(x="low:Q", x2="high:Q")
    return (bars + whiskers).properties(height=190)


def neighbor_curve_chart(result: EvaluationResult) -> alt.Chart:
    frame = pd.DataFrame(
        {"k": list(result.neighbor_curve), "ndcg": list(result.neighbor_curve.values())}
    )
    best = frame[frame["k"] == result.best_neighbors]
    line = (
        alt.Chart(frame)
        .mark_line(point=True, color=BLUE)
        .encode(
            x=alt.X("k:Q", scale=alt.Scale(type="log"), title="Jumlah tetangga (k)"),
            y=alt.Y("ndcg:Q", title="NDCG@10 (validation)", scale=alt.Scale(zero=False)),
            tooltip=["k", alt.Tooltip("ndcg:Q", format=".4f")],
        )
    )
    mark = (
        alt.Chart(best).mark_point(size=160, color=ORANGE, filled=True).encode(x="k:Q", y="ndcg:Q")
    )
    return (line + mark).properties(height=260)


def weight_grid_chart(result: EvaluationResult) -> alt.Chart:
    grid = result.grid.copy()
    grid["Bobot"] = grid["weights"].map(
        lambda w: ", ".join(
            f"{COMPONENT_LABELS[c]} {x / sum(w):.1f}"
            for c, x in zip(COMPONENTS, w, strict=True)
            if x
        )
    )
    grid["coverage_pct"] = grid["coverage"] * 100
    chosen = grid[grid["weights"] == result.weights_balanced]
    tips = [
        "Bobot",
        alt.Tooltip("ndcg:Q", format=".4f"),
        alt.Tooltip("coverage_pct:Q", format=".1f"),
    ]
    points = (
        alt.Chart(grid)
        .mark_circle(size=60, opacity=0.6, color=BLUE)
        .encode(
            x=alt.X("coverage_pct:Q", title="Coverage@10 (% katalog)"),
            y=alt.Y("ndcg:Q", title="NDCG@10 (validation)", scale=alt.Scale(zero=False)),
            tooltip=tips,
        )
    )
    mark = (
        alt.Chart(chosen)
        .mark_point(size=200, filled=True, color=ORANGE)
        .encode(x="coverage_pct:Q", y="ndcg:Q", tooltip=tips)
    )
    return (points + mark).properties(height=300)


def report_table(result: EvaluationResult, k: int) -> pd.DataFrame:
    table = pd.DataFrame(
        {
            f"{m}@{k}": result.report.apply(
                lambda row, m=m: f"{row[f'{m}@{k}']:.4f} ± {row[f'{m}@{k}_ci']:.4f}", axis=1
            )
            for m in METRICS
        }
    )
    table[f"Coverage@{k}"] = result.report[f"Coverage@{k}"].map("{:.1%}".format)
    return table


def tab_evaluation(paths: Paths) -> None:
    """Evaluasi offline pada dataset (split train/test per user)."""
    st.subheader("Evaluasi offline")
    st.write(
        "Menyembunyikan sebagian game tiap user, lalu mengukur seberapa sering model "
        "menebaknya. Tuning jumlah tetangga dan bobot memakai user *validation*; laporan akhir "
        "memakai user *test*."
    )
    if not paths.user_csv.exists():
        st.warning(
            f"Dataset tidak ditemukan di `{paths.dataset_dir}`; evaluasi tidak bisa dijalankan."
        )
        return
    if st.button("Jalankan evaluasi (sekitar 30 detik)"):
        st.session_state["eval_requested"] = True
    if not st.session_state.get("eval_requested"):
        st.info("Tekan tombol di atas untuk menjalankan evaluasi.")
        return

    with st.spinner("Menjalankan evaluasi..."):
        result = run_cached_evaluation(str(paths.root))

    cols = st.columns(4)
    cols[0].metric("User eval", f"{result.n_eval_users:,}".replace(",", "."))
    cols[1].metric("Validation / test", f"{result.n_val} / {result.n_test}")
    cols[2].metric("Tetangga terbaik", result.best_neighbors)
    cols[3].metric("NDCG@10 validation", f"{result.val_ndcg:.3f}")

    cfg = EvalConfig()
    k = st.radio("K", cfg.report_ks, index=len(cfg.report_ks) - 1, horizontal=True)
    st.dataframe(report_table(result, k), width="stretch")
    st.caption("± = setengah lebar selang kepercayaan 95% (bootstrap antar user).")

    left, right = st.columns(2)
    left.altair_chart(metric_bars(result.report, "HitRate", k), width="stretch")
    right.altair_chart(metric_bars(result.report, "NDCG", k), width="stretch")

    left, right = st.columns(2)
    left.markdown("**Tuning jumlah tetangga (user-based CF)**")
    left.altair_chart(neighbor_curve_chart(result), width="stretch")
    right.markdown("**Trade-off akurasi vs variasi untuk tiap kombinasi bobot**")
    right.altair_chart(weight_grid_chart(result), width="stretch")

    if st.button("Simpan hasil tuning (dipakai saat build)"):
        save_tuning(paths.tuning_file, result.tuning_dict())
        st.success(
            f"Tersimpan di `{paths.tuning_file}`. "
            "Bangun ulang artifact di sidebar untuk menerapkan."
        )


def tab_about(rec: Recommender) -> None:
    st.subheader("Cara kerja")
    st.markdown(
        """
Skor akhir sebuah game untuk user adalah **jumlah berbobot** dari empat komponen, masing-masing
dinormalisasi ke skala 0-1 per user. Game yang sudah dimainkan tidak direkomendasikan lagi.

| Komponen | Ide |
|---|---|
| Popularitas | game yang dimainkan paling banyak user |
| Content-based | game mirip (genre, kategori, tag) dengan game yang paling lama dimainkan |
| User-based CF | pinjam game dari user yang pola mainnya mirip |
| Item-based CF | game yang sering dimainkan bersama game yang sudah kamu mainkan |

User baru yang hanya memilih game favorit diperlakukan seperti user dengan riwayat sebanyak
pilihannya; tanpa pilihan, hasilnya hanya popularitas.
"""
    )
    st.subheader("Keterbatasan")
    st.markdown(
        """
- Evaluasi hanya mencakup user dengan minimal 3 game; kualitas untuk user 1-2 game belum terukur.
- Split train/test acak karena data tidak punya waktu; bobot dituning pada satu split validation.
- Pencocokan nama game antar dataset hanya sekitar 77%.
"""
    )
    st.caption(f"Model memuat {rec.n_users} user dan {rec.n_items} game.")


# ------------------------------------------------------------------------------- aplikasi
def render() -> None:
    st.title("Recommender System")
    st.caption("Hybrid: popularitas + content-based + user-based CF + item-based CF")

    paths = get_paths()
    rec = ensure_model(paths)
    top_n = sidebar(rec, paths)

    user_tab, new_tab, eval_tab, about_tab, flow_tab = st.tabs(
        ["Rekomendasi user", "User baru", "Evaluasi", "Tentang", "Alur Recommender System"]
    )
    with user_tab:
        tab_user(rec, top_n)
    with new_tab:
        tab_new_user(rec, top_n)
    with eval_tab:
        tab_evaluation(paths)
    with about_tab:
        tab_about(rec)
    with flow_tab:
        render_flow(rec)


render()
