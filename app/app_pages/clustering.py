"""Halaman Clustering EPL untuk hub ML.

Halaman ini hanya memanggil paket ``eplcluster`` (folder ``clustering-epl/``); tidak ada logika
model di sini.

Variabel lingkungan opsional:
    EPLCLUSTER_ROOT  folder berisi ``dataset/`` dan ``artifacts/`` (bawaan: clustering-epl/)
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # agar `clustering_common` terimpor

import altair as alt
import pandas as pd
import streamlit as st

from clustering_common import (
    BLUE,
    CLUSTER_COLORS,
    ORANGE,
    POSITION_COLORS,
    ensure_model,
    get_paths,
    rebuild_artifact,
)
from clustering_flow_view import render_flow
from eplcluster.analysis import cluster_by_position, compare_imputation, sensitivity_analysis
from eplcluster.config import ModelConfig, Paths
from eplcluster.data import clean_players, load_raw
from eplcluster.service import ClusterModel, clean_feature_name

DEFAULT_PLAYER = "N'Golo Kanté"
ROBUST_ARI = 0.8  # garis acuan: pengelompokan dianggap "serupa" di atas ini


# --------------------------------------------------------------------------- infrastruktur
@st.cache_data(show_spinner=False)
def run_advanced_analysis(root: str, cfg: ModelConfig) -> dict:
    """Analisis lanjutan (sekitar setengah menit), di-cache selama sesi server."""
    raw = load_raw(Paths(root=Path(root)).players_csv)
    players = clean_players(raw)
    by_position = {
        position: {
            "k": model.k,
            "n": model.n_players,
            "silhouette": model.quality()["silhouette"],
            "summary": model.summary(),
        }
        for position, model in cluster_by_position(players, cfg).items()
    }
    return {
        "sensitivity": sensitivity_analysis(players, cfg),
        "imputation": compare_imputation(raw, cfg),
        "by_position": by_position,
    }


def cluster_scale(model: ClusterModel, labels: dict[int, str]) -> alt.Scale:
    return alt.Scale(
        domain=[labels[c] for c in range(model.k)], range=list(CLUSTER_COLORS[: model.k])
    )


# ------------------------------------------------------------------------------ tampilan
def sidebar(model: ClusterModel, paths: Paths) -> None:
    with st.sidebar:
        st.header("Model")
        quality = model.quality()
        col_a, col_b = st.columns(2)
        col_a.metric("Pemain", model.n_players)
        col_b.metric("Cluster", model.k)
        col_a.metric("Silhouette", f"{quality['silhouette']:.2f}")
        col_b.metric("Komponen PCA", quality["n_components"])
        st.caption(
            f"Variance dijelaskan {quality['variance_explained']:.0%} "
            f"(2 komponen pertama {model.explained_variance[:2].sum():.0%})."
        )
        st.caption(f"Pemain minimal {model.cfg.min_appearances} laga; kiper tidak diikutkan.")
        created = model.metadata.get("created_at")
        if created:
            st.caption(f"Artifact dibuat: {created}")
        with st.expander("Pengelolaan"):
            st.caption("Latih ulang model dari dataset.")
            if st.button("Latih ulang model"):
                rebuild_artifact(paths)


def tab_map(model: ClusterModel, labels: dict[int, str]) -> None:
    """Peta cluster pada dua komponen PCA pertama."""
    st.subheader("Peta cluster")
    coords = model.coordinates().assign(cluster_label=lambda d: d["cluster"].map(labels))

    col_a, col_b, col_c = st.columns([1, 2, 1], vertical_alignment="bottom")
    color_by = col_a.radio(
        "Warna berdasarkan", ["Cluster", "Posisi"], key="map_color", horizontal=True
    )
    positions = col_b.multiselect(
        "Tampilkan posisi",
        sorted(coords["Position"].unique()),
        default=sorted(coords["Position"].unique()),
        key="map_positions",
    )
    show_hybrid = col_c.toggle("Lingkari pemain hibrida", value=True, key="map_hybrid")
    highlight = st.selectbox(
        "Sorot pemain (opsional)",
        ["", *sorted(coords["Name"])],
        key="map_highlight",
        format_func=lambda n: n or "(tidak ada)",
    )

    data = coords[coords["Position"].isin(positions)]
    if color_by == "Cluster":
        color = alt.Color("cluster_label:N", title="Cluster", scale=cluster_scale(model, labels))
    else:
        color = alt.Color(
            "Position:N",
            title="Posisi",
            scale=alt.Scale(domain=list(POSITION_COLORS), range=list(POSITION_COLORS.values())),
        )
    var = model.explained_variance
    tooltip = [
        "Name",
        "Position",
        alt.Tooltip("cluster_label:N", title="Cluster"),
        alt.Tooltip("peluang:Q", title="Peluang cluster", format=".0%"),
        "Appearances",
    ]
    layers = (
        alt.Chart(data)
        .mark_circle(size=90, opacity=0.75)
        .encode(
            x=alt.X("PC1:Q", title=f"PC1 ({var[0]:.0%} variance)"),
            y=alt.Y("PC2:Q", title=f"PC2 ({var[1]:.0%} variance)" if len(var) > 1 else "PC2"),
            color=color,
            tooltip=tooltip,
        )
    )
    if show_hybrid and data["hibrida"].any():
        layers += (
            alt.Chart(data[data["hibrida"]])
            .mark_point(size=190, filled=False, color="black", strokeWidth=1.2)
            .encode(x="PC1:Q", y="PC2:Q", tooltip=tooltip)
        )
    if highlight:
        layers += (
            alt.Chart(data[data["Name"] == highlight])
            .mark_point(shape="diamond", size=420, filled=True, color="red", stroke="black")
            .encode(x="PC1:Q", y="PC2:Q", tooltip=tooltip)
        )
    st.altair_chart(layers.interactive().properties(height=560), width="stretch")
    st.caption(
        f"Dua komponen pertama hanya menjelaskan {var[:2].sum():.0%} variance; clustering memakai "
        f"{model.z.shape[1]} komponen, jadi cluster yang tampak bertumpuk di sini belum tentu "
        "bertumpuk di ruang aslinya. Lingkaran hitam = pemain berperan hibrida."
    )


def profile_heatmap(model: ClusterModel, labels: dict[int, str]) -> alt.Chart:
    z = model.transformed_profile()
    raw = model.profile()
    frame = z.reset_index().melt(id_vars="cluster", var_name="fitur", value_name="skor")
    raw_long = raw.reset_index().melt(id_vars="cluster", var_name="fitur", value_name="nilai")
    frame = frame.merge(raw_long, on=["cluster", "fitur"])
    frame["Cluster"] = frame["cluster"].map(labels)
    frame["Fitur"] = frame["fitur"].map(clean_feature_name)
    order = [clean_feature_name(c) for c in z.columns]
    base = alt.Chart(frame).encode(
        x=alt.X("Cluster:N", sort=[labels[c] for c in range(model.k)], title=None),
        y=alt.Y("Fitur:N", sort=order, title=None),
    )
    rects = base.mark_rect().encode(
        color=alt.Color(
            "skor:Q", title="Relatif", scale=alt.Scale(scheme="redblue", domainMid=0, reverse=True)
        ),
        tooltip=["Cluster", "Fitur", alt.Tooltip("nilai:Q", title="Median", format=".3f")],
    )
    text = base.mark_text(fontSize=10).encode(text=alt.Text("nilai:Q", format=".2f"))
    return (rects + text).properties(height=24 * len(order) + 40)


def tab_profile(model: ClusterModel, labels: dict[int, str]) -> None:
    st.subheader("Profil cluster")
    st.dataframe(model.summary(), width="stretch")

    left, right = st.columns(2)
    sizes = model.cluster_sizes().reset_index()
    sizes.columns = ["cluster", "ukuran"]
    sizes["Cluster"] = sizes["cluster"].map(labels)
    left.markdown("**Ukuran cluster**")
    left.altair_chart(
        alt.Chart(sizes)
        .mark_bar()
        .encode(
            x=alt.X("ukuran:Q", title="Jumlah pemain"),
            y=alt.Y("Cluster:N", sort=None, title=None),
            color=alt.Color("Cluster:N", scale=cluster_scale(model, labels), legend=None),
            tooltip=["Cluster", "ukuran"],
        ),
        width="stretch",
    )
    comp = model.players.assign(Cluster=lambda d: d["cluster"].map(labels))
    comp = comp.groupby(["Cluster", "Position"]).size().rename("pemain").reset_index()
    right.markdown("**Komposisi posisi tiap cluster**")
    right.altair_chart(
        alt.Chart(comp)
        .mark_bar()
        .encode(
            x=alt.X("pemain:Q", stack="normalize", title="Porsi", axis=alt.Axis(format="%")),
            y=alt.Y("Cluster:N", sort=[labels[c] for c in range(model.k)], title=None),
            color=alt.Color(
                "Position:N",
                scale=alt.Scale(domain=list(POSITION_COLORS), range=list(POSITION_COLORS.values())),
            ),
            tooltip=["Cluster", "Position", "pemain"],
        ),
        width="stretch",
    )

    st.markdown("**Profil fitur** (warna = relatif antar cluster, angka = median per penampilan)")
    st.altair_chart(profile_heatmap(model, labels), width="stretch")


def tab_similar(model: ClusterModel, labels: dict[int, str]) -> None:
    st.subheader("Pemain serupa")
    names = sorted(model.players["Name"])
    default = names.index(DEFAULT_PLAYER) if DEFAULT_PLAYER in names else 0
    col_a, col_b = st.columns([2, 1])
    player = col_a.selectbox("Pemain", names, index=default, key="similar_player")
    top_n = col_b.slider("Jumlah hasil", 3, 30, 10, key="similar_top")
    col_c, col_d = st.columns([1, 2], vertical_alignment="bottom")
    same_cluster = col_c.checkbox("Hanya cluster yang sama", key="similar_same")
    positions = col_d.multiselect(
        "Batasi posisi", sorted(model.players["Position"].unique()), key="similar_positions"
    )

    own = model.cluster_of(player)
    info = model.players[model.players["Name"] == player].iloc[0]
    st.markdown(
        f"**{player}** ({info['Position']}, {int(info['Appearances'])} laga) berada di "
        f"**{labels[own]}**."
    )
    frame = model.similar_players(
        player, top_n, same_cluster=same_cluster, positions=positions or None
    )
    if frame.empty:
        st.info("Tidak ada pemain yang memenuhi filter ini.")
    else:
        frame = frame.assign(cluster=frame["cluster"].map(labels))
        st.dataframe(
            frame,
            hide_index=True,
            width="stretch",
            column_config={
                "Name": st.column_config.TextColumn("Pemain"),
                "Position": st.column_config.TextColumn("Posisi"),
                "cluster": st.column_config.TextColumn("Cluster"),
                "jarak": st.column_config.NumberColumn("Jarak", format="%.2f"),
                "kemiripan": st.column_config.ProgressColumn(
                    "Kemiripan", min_value=0.0, max_value=1.0, format="%.2f"
                ),
            },
        )
    member = model.membership(player).rename("peluang").reset_index()
    member["Cluster"] = member["cluster"].map(labels)
    st.markdown("**Peluang keanggotaan cluster** (Gaussian Mixture berbasis centroid KMeans)")
    st.altair_chart(
        alt.Chart(member)
        .mark_bar()
        .encode(
            x=alt.X("peluang:Q", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
            y=alt.Y("Cluster:N", sort=[labels[c] for c in range(model.k)], title=None),
            color=alt.Color("Cluster:N", scale=cluster_scale(model, labels), legend=None),
            tooltip=["Cluster", alt.Tooltip("peluang:Q", format=".1%")],
        )
        .properties(height=30 * model.k + 20),
        width="stretch",
    )


def tab_hybrid(model: ClusterModel, labels: dict[int, str]) -> None:
    st.subheader("Pemain berperan hibrida")
    st.write(
        "Silhouette yang rendah berarti banyak pemain berada di perbatasan dua gaya bermain. "
        "Di sini pemain yang peluang cluster tertingginya di bawah batas dianggap hibrida; "
        "diurutkan dari yang paling ambigu."
    )
    threshold = st.slider(
        "Batas peluang tertinggi",
        0.30,
        0.95,
        float(model.cfg.soft_threshold),
        0.05,
        key="hybrid_threshold",
    )
    frame = model.hybrid_players(threshold)
    st.metric("Pemain hibrida", f"{len(frame)} dari {model.n_players}")
    if frame.empty:
        st.info("Tidak ada pemain di bawah batas ini.")
        return
    shown = frame.assign(
        cluster=frame["cluster"].map(labels),
        cluster_1=frame["cluster_1"].map(labels),
        cluster_2=frame["cluster_2"].map(labels),
    )
    st.dataframe(
        shown,
        hide_index=True,
        width="stretch",
        column_config={
            "Name": "Pemain",
            "Position": "Posisi",
            "cluster": "Cluster (KMeans)",
            "cluster_1": "Cluster terdekat",
            "peluang_1": st.column_config.ProgressColumn(
                "Peluang", min_value=0.0, max_value=1.0, format="%.2f"
            ),
            "cluster_2": "Cluster kedua",
            "peluang_2": st.column_config.ProgressColumn(
                "Peluang kedua", min_value=0.0, max_value=1.0, format="%.2f"
            ),
        },
    )


def tab_evaluation(model: ClusterModel, labels: dict[int, str], paths: Paths) -> None:
    st.subheader("Evaluasi jumlah cluster")
    if model.eval_df is None:
        st.info("Model ini dilatih dengan k tetap, jadi tidak ada tabel evaluasi k.")
    else:
        st.write(
            "Tiap k dinilai dengan silhouette, Davies-Bouldin (DBI), Calinski-Harabasz, dan "
            "stabilitas antar inisialisasi acak. k dipilih dari rata-rata peringkat pada rentang "
            f"kandidat {model.cfg.k_min}-{model.cfg.k_max} (lebih banyak dari jumlah posisi)."
        )
        st.dataframe(model.eval_df.round(3), hide_index=True, width="stretch")
        long = model.eval_df.melt(
            id_vars="k",
            value_vars=["silhouette", "dbi", "calinski", "stability_ari"],
            var_name="metrik",
            value_name="nilai",
        )
        base = alt.Chart(long).encode(x=alt.X("k:O", title="Jumlah cluster (k)"))
        line = base.mark_line(point=True, color=BLUE).encode(
            y=alt.Y("nilai:Q", scale=alt.Scale(zero=False), title=None)
        )
        chosen = base.mark_rule(color=ORANGE, strokeDash=[4, 3]).transform_filter(
            alt.datum.k == model.k
        )
        st.altair_chart(
            alt.layer(line, chosen, data=long)
            .properties(height=150)
            .facet(facet=alt.Facet("metrik:N", title=None), columns=2)
            .resolve_scale(y="independent"),
            width="stretch",
        )
        if model.ranks is not None:
            st.markdown(f"**Peringkat kandidat** (terpilih k = {model.k}; peringkat 1 = terbaik)")
            st.dataframe(model.ranks.round(2), width="stretch")

    st.divider()
    st.subheader("Seberapa kuat hasil ini?")
    st.write(
        "Menjalankan ulang pipeline dengan satu keputusan diubah pada satu waktu, membandingkan "
        "dengan hasil dasar (ARI 1 = pengelompokan identik, 0 = setara acak), lalu menguji "
        "dampak imputasi dan clustering per posisi."
    )
    if not paths.players_csv.exists():
        st.warning(
            f"Dataset tidak ditemukan di `{paths.dataset_dir}`; analisis tidak bisa dijalankan."
        )
        return
    if st.button("Jalankan analisis lanjutan (sekitar 30 detik)", key="run_advanced"):
        st.session_state["advanced_requested"] = True
    if not st.session_state.get("advanced_requested"):
        st.info("Tekan tombol di atas untuk menjalankan analisis.")
        return
    with st.spinner("Menjalankan analisis..."):
        result = run_advanced_analysis(str(paths.root), model.cfg)
    show_advanced(model, labels, result)


def show_advanced(model: ClusterModel, labels: dict[int, str], result: dict) -> None:
    sens = result["sensitivity"].copy()
    sens["Variasi"] = sens["parameter"] + " = " + sens["nilai"].astype(str)
    st.markdown("**Sensitivitas terhadap pilihan konfigurasi**")
    st.dataframe(sens.drop(columns="Variasi").round(3), hide_index=True, width="stretch")
    variants = sens[sens["parameter"] != "baseline"]
    bars = (
        alt.Chart(variants)
        .mark_bar(color=BLUE)
        .encode(
            x=alt.X(
                "ari_k_tetap:Q",
                title="ARI terhadap hasil dasar (k tetap)",
                scale=alt.Scale(domain=[0, 1]),
            ),
            y=alt.Y("Variasi:N", sort=None, title=None),
            tooltip=["Variasi", alt.Tooltip("ari_k_tetap:Q", format=".3f"), "k_terpilih"],
        )
    )
    rule = (
        alt.Chart(pd.DataFrame({"x": [ROBUST_ARI]}))
        .mark_rule(color=ORANGE, strokeDash=[4, 3])
        .encode(x="x:Q")
    )
    st.altair_chart((bars + rule).properties(height=28 * len(variants) + 30), width="stretch")
    st.caption(
        f"Garis oranye = {ROBUST_ARI}. Hasil stabil terhadap batas laga, ambang korelasi, "
        "variance PCA, dan seed; yang paling mengubahnya adalah membuang statistik lanjutan."
    )

    imp = result["imputation"]
    st.markdown("**Dampak imputasi** (model dasar vs hanya pemain berdata lengkap)")
    cols = st.columns(4)
    cols[0].metric("Pemain terimputasi", f"{imp.n_imputed} / {imp.n_modelled}")
    cols[1].metric("k complete-case", imp.k_complete)
    cols[2].metric("ARI (k dasar)", f"{imp.ari_k_tetap:.2f}")
    cols[3].metric("ARI (k otomatis)", f"{imp.ari_k_otomatis:.2f}")
    share = imp.imputed_share.reset_index()
    share["Cluster"] = share["cluster"].map(labels)
    st.altair_chart(
        alt.Chart(share)
        .mark_bar(color=ORANGE)
        .encode(
            x=alt.X(
                "porsi_terimputasi:Q",
                title="Porsi pemain terimputasi",
                axis=alt.Axis(format="%"),
                scale=alt.Scale(domain=[0, 1]),
            ),
            y=alt.Y("Cluster:N", sort=[labels[c] for c in range(model.k)], title=None),
            tooltip=["Cluster", alt.Tooltip("porsi_terimputasi:Q", format=".0%")],
        )
        .properties(height=30 * model.k + 20),
        width="stretch",
    )
    st.caption(
        "Pemain terimputasi tidak tersebar acak: terkonsentrasi di cluster tertentu (terutama "
        "penyerang), jadi pemisahan di dalam kelompok itu lebih bergantung pada asumsi imputasi."
    )

    st.markdown("**Clustering terpisah per posisi** (sub-peran di dalam posisi)")
    for position, info in result["by_position"].items():
        with st.expander(
            f"{position}: k = {info['k']} ({info['n']} pemain, silhouette {info['silhouette']:.2f})"
        ):
            st.dataframe(info["summary"], width="stretch")


def tab_about(model: ClusterModel) -> None:
    st.subheader("Cara kerja")
    st.markdown(
        """
1. **Cleaning**: kiper dibuang; kolom tembakan dibuang (tidak dicatat untuk bek); statistik lanjutan
   yang kosong diisi median seluruh pemain.
2. **Fitur**: pemain dengan minimal 5 laga; semua hitungan diubah menjadi *per penampilan*; fitur
   redundan (korelasi > 0,9) dibuang. `Position` **tidak** dipakai sebagai fitur.
3. **Transformasi**: Yeo-Johnson (menormalkan distribusi miring) lalu dipotong di +-3.
4. **PCA** hingga 80% variance, lalu **KMeans** pada ruang PCA. k dipilih dari rata-rata peringkat
   silhouette, DBI, Calinski-Harabasz, dan stabilitas.
5. **Pemain serupa** = tetangga terdekat di ruang PCA. **Hibrida** = peluang keanggotaan lunak
   (Gaussian Mixture berpusat pada centroid KMeans) yang tidak dominan.
"""
    )
    st.subheader("Keterbatasan")
    st.markdown(
        """
- Silhouette rendah (sekitar 0,2): gaya bermain membentuk kontinum, bukan kelompok yang terpisah
  tegas. Perlakukan cluster sebagai kecenderungan, bukan kotak yang kaku.
- Statistik lanjutan (duel, udara, through ball, dst.) hampir tidak tercatat untuk penyerang:
  89 dari 93 penyerang (96%) nilainya diimputasi. Fitur yang konstan itu tidak informatif dan
  pemisahan di antara penyerang bergantung padanya. Membuangnya (`eplcluster --no-advanced-stats
  build`) mengubah hasil cukup besar (ARI 0,53). Lihat tab *Evaluasi*.
- Data adalah potret 24 September 2020 dan statistik karier total.
- Nomor cluster bisa bergeser jika versi library berubah; gunakan ringkasan otomatis untuk membaca.
"""
    )
    st.caption(f"Model memuat {model.n_players} pemain dalam {model.k} cluster.")


# ------------------------------------------------------------------------------- aplikasi
def render() -> None:
    st.title("Clustering EPL")
    st.caption(
        "Gaya bermain pemain Premier League: PCA + KMeans, pemain serupa, dan analisis lanjutan"
    )

    paths = get_paths()
    model = ensure_model(paths)
    sidebar(model, paths)
    labels = model.short_labels()

    map_tab, profile_tab, similar_tab, hybrid_tab, eval_tab, about_tab, flow_tab = st.tabs(
        [
            "Peta cluster",
            "Profil cluster",
            "Pemain serupa",
            "Pemain hibrida",
            "Evaluasi",
            "Tentang",
            "Alur Clustering",
        ]
    )
    with map_tab:
        tab_map(model, labels)
    with profile_tab:
        tab_profile(model, labels)
    with similar_tab:
        tab_similar(model, labels)
    with hybrid_tab:
        tab_hybrid(model, labels)
    with eval_tab:
        tab_evaluation(model, labels, paths)
    with about_tab:
        tab_about(model)
    with flow_tab:
        render_flow(model, labels)


render()
