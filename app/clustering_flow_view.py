"""Tab "Alur Clustering": penjelasan bertahap dari statistik pemain sampai kelompok gaya bermain.

Memakai perumpamaan "scout klub yang menata pemain di lapangan", dan semua contoh dihitung dari
model yang sedang dimuat (bukan angka karangan). Hanya memanggil ``eplcluster``; tidak ada logika
model di sini.
"""

from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from clustering_common import BLUE, CLUSTER_COLORS, ORANGE
from eplcluster.features import PER_MATCH_SUFFIX
from eplcluster.service import ClusterModel, clean_feature_name

DEFAULT_PLAYER = "N'Golo Kanté"

FLOW_DOT = r"""
digraph G {
  rankdir=TB; bgcolor="transparent"; nodesep=0.35; ranksep=0.42; compound=true;
  node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=13, color="#9aa0a6",
        fillcolor="#f1f3f4", fontcolor="#202124", margin="0.18,0.1"];
  edge [color="#80868b", arrowsize=0.8];

  subgraph cluster_prep {
    label="Menyiapkan bahan"; fontname="Helvetica"; fontsize=12;
    fontcolor="#80868b"; color="#9aa0a6"; style="dashed";
    raw   [label="Statistik karier\ntiap pemain"];
    clean [label="Buang kiper, pemain < 5 laga,\nkolom yang tidak berlaku"];
    per   [label="Bagi dengan jumlah laga\n(per penampilan)", fillcolor="#e8f0fe"];
    prune [label="Buang statistik kembar\n(korelasi > 0,9)", fillcolor="#e8f0fe"];
    raw -> clean -> per -> prune;
  }

  subgraph cluster_model {
    label="Membentuk kelompok"; fontname="Helvetica"; fontsize=12;
    fontcolor="#80868b"; color="#9aa0a6"; style="dashed";
    power [label="Luruskan sebaran &\nsamakan skala", fillcolor="#d2e3fc"];
    pca   [label="PCA: ringkas ke\nbeberapa sumbu", fillcolor="#fde2d6"];
    k     [label="Uji beberapa jumlah\nkelompok (k)", fillcolor="#cdeee1"];
    km    [label="KMeans: tiap pemain\nmasuk kelompok terdekat", fillcolor="#fbeab8"];
    power -> pca -> k -> km;
  }

  out [label="Tipe pemain, pemain serupa,\ndan pemain hibrida", fillcolor="#fce8e6"];
  prune -> power;
  km -> out;
}
"""


# ----------------------------------------------------------------------------- bantu
def player_index(model: ClusterModel, name: str) -> int:
    """Posisi baris pemain pada model (nama pertama bila ada kembar)."""
    return int(np.flatnonzero(model.players["Name"].to_numpy() == name)[0])


def pick_player(model: ClusterModel) -> str:
    key = "cflow_player"
    names = sorted(model.players["Name"])
    if key not in st.session_state or st.session_state[key] not in names:
        st.session_state[key] = DEFAULT_PLAYER if DEFAULT_PLAYER in names else names[0]
    return st.selectbox("Pemain untuk contoh", names, key=key)


def cluster_scale(labels: dict[int, str], k: int) -> alt.Scale:
    return alt.Scale(domain=[labels[c] for c in range(k)], range=list(CLUSTER_COLORS[:k]))


def histogram(values: np.ndarray, title: str, color: str) -> alt.Chart:
    return (
        alt.Chart(pd.DataFrame({"nilai": values}), title=title)
        .mark_bar(color=color)
        .encode(
            x=alt.X("nilai:Q", bin=alt.Bin(maxbins=25), title=None),
            y=alt.Y("count():Q", title="Jumlah pemain"),
        )
        .properties(height=180)
    )


# --------------------------------------------------------------------------- bagian
def section_overview() -> None:
    st.subheader("Alur Clustering")
    st.markdown(
        """
**Bayangkan seorang scout klub** yang memegang kartu statistik ratusan pemain. Ia tidak mau
mengelompokkan berdasarkan posisi di susunan pemain, tetapi **berdasarkan cara mereka bermain**.
Maka ia menata semua pemain di sebuah lapangan besar: pemain yang gayanya mirip berdiri
berdekatan. Lalu ia menancapkan beberapa patok, dan tiap pemain bergabung dengan patok
terdekatnya. Satu patok = satu tipe pemain.

Bagian ini menelusuri langkah itu satu per satu, **memakai data dan model yang sama dengan tab
lainnya**. Posisi pemain tidak pernah dipakai untuk menata; ia hanya dipakai sesudahnya untuk
memeriksa apakah hasilnya masuk akal.
"""
    )
    st.graphviz_chart(FLOW_DOT, width="stretch")
    st.caption("Atas: menyiapkan bahan. Bawah: menata pemain dan membentuk kelompok.")


def section_data(model: ClusterModel) -> None:
    st.markdown("#### 1. Bahan baku: kartu statistik pemain")
    st.markdown(
        "Satu baris per pemain, satu kolom per statistik (gol, tekel, umpan silang, dan "
        "seterusnya). Sebelum dipakai, data dirapikan: **kiper dibuang** (statistiknya berbeda "
        "total), pemain dengan "
        f"**kurang dari {model.cfg.min_appearances} laga dibuang** (angkanya terlalu tidak "
        "stabil), dan kolom yang tidak berlaku untuk semua posisi dibuang (misalnya tembakan, "
        "yang tidak dicatat untuk bek)."
    )
    cols = st.columns(4)
    cols[0].metric("Pemain dianalisis", model.n_players)
    cols[1].metric("Statistik dipakai", model.features.shape[1])
    cols[2].metric("Statistik kembar dibuang", len(model.prune_log))
    cols[3].metric("Batas laga minimal", model.cfg.min_appearances)
    st.info(
        "**`Position` dan `Name` tidak ikut menjadi bahan.** Kalau posisi ikut, kelompok yang "
        "dihasilkan hanya akan mengulang posisi yang sudah diketahui."
    )


def section_per_match(model: ClusterModel, name: str) -> None:
    st.markdown("#### 2. Adil untuk semua: bagi dengan jumlah laga")
    st.markdown(
        "Pemain senior otomatis punya total tekel dan gol lebih besar hanya karena bermain lebih "
        "lama. Maka semua hitungan **dibagi jumlah laga**, sehingga yang dibandingkan adalah "
        "*seberapa sering* pemain melakukannya, bukan seberapa lama kariernya."
    )
    idx = player_index(model, name)
    info = model.players.iloc[idx]
    appearances = float(info["Appearances"])
    z = pd.Series(
        model.pipeline[:2].transform(model.features.iloc[[idx]])[0], index=model.features.columns
    )
    counts = [c for c in model.features.columns if c.endswith(PER_MATCH_SUFFIX)]
    top = z[counts].abs().nlargest(5).index if counts else []
    if len(top):
        table = pd.DataFrame(
            {
                "Statistik": [clean_feature_name(c) for c in top],
                "Total karier": [round(model.features.iloc[idx][c] * appearances) for c in top],
                "Laga": int(appearances),
                "Per laga": [round(float(model.features.iloc[idx][c]), 3) for c in top],
            }
        )
        st.markdown(f"**Contoh: {name}** ({info['Position']}), lima statistik paling menonjol:")
        st.dataframe(table, hide_index=True, width="stretch")

    log = model.prune_log
    st.markdown(
        "Statistik yang **hampir kembar** juga dibuang supaya satu hal tidak dihitung dua kali "
        f"(korelasi di atas {model.cfg.corr_threshold:.0%}). Dari dua statistik yang kembar, yang "
        "lebih banyak berkorelasi dengan statistik lain yang dibuang."
    )
    if log.empty:
        st.caption("Tidak ada pasangan statistik yang kembar pada model ini.")
    else:
        shown = log.assign(
            fitur_1=log["fitur_1"].map(clean_feature_name),
            fitur_2=log["fitur_2"].map(clean_feature_name),
            dibuang=log["dibuang"].map(clean_feature_name),
            korelasi=log["korelasi"].round(3),
        )
        st.dataframe(shown, hide_index=True, width="stretch")


def section_scale(model: ClusterModel) -> None:
    st.markdown("#### 3. Meluruskan sebaran dan menyamakan skala")
    st.markdown(
        """
Sebagian besar pemain jarang mencetak gol atau melakukan kartu merah, sementara segelintir
pemain angkanya sangat tinggi. Sebarannya **miring**, dan satu pemain ekstrem bisa menyeret hasil.
Maka tiap statistik diubah dengan **Yeo-Johnson** (meluruskan sebaran) lalu diseragamkan
(rata-rata 0, sebaran 1), dan nilai ekstrem **dipotong di ±3**. Dengan begitu tekel (puluhan)
dan akurasi umpan (0 sampai 1) bisa dibandingkan setara. Contoh pada statistik yang paling miring:
"""
    )
    features = model.features
    skew = features.skew().abs()
    column = str(skew.idxmax())
    before = features[column].to_numpy(dtype=float)
    after = model.pipeline["power"].transform(features)[:, list(features.columns).index(column)]
    left, right = st.columns(2)
    left.altair_chart(histogram(before, "Sebelum (miring)", ORANGE), width="stretch")
    right.altair_chart(histogram(after, "Sesudah (lebih simetris)", BLUE), width="stretch")
    st.caption(
        f"Statistik: **{clean_feature_name(column)}**. Kemiringan turun dari "
        f"{float(pd.Series(before).skew()):.1f} menjadi {float(pd.Series(after).skew()):.1f}."
    )


def section_pca(model: ClusterModel) -> None:
    st.markdown("#### 4. Meringkas dengan PCA")
    st.markdown(
        """
Puluhan statistik itu banyak yang saling berkaitan (pemain yang banyak menyundul biasanya juga
banyak membuang bola). **PCA** merangkum semuanya menjadi beberapa **sumbu baru** yang masing-masing
menangkap satu pola besar, diurutkan dari yang paling banyak menjelaskan perbedaan antar pemain.
Hanya sumbu secukupnya yang disimpan, sampai mencakup sekitar
"""
        + f"**{model.cfg.variance_target:.0%}** informasi: **{model.z.shape[1]} sumbu**."
    )
    var = model.explained_variance
    frame = pd.DataFrame(
        {"Sumbu": [f"PC{i + 1}" for i in range(len(var))], "porsi": var, "kumulatif": var.cumsum()}
    )
    base = alt.Chart(frame).encode(x=alt.X("Sumbu:N", sort=None, title=None))
    bars = base.mark_bar(color=BLUE).encode(
        y=alt.Y("porsi:Q", title="Porsi informasi", axis=alt.Axis(format="%")),
        tooltip=["Sumbu", alt.Tooltip("porsi:Q", format=".1%")],
    )
    line = base.mark_line(color=ORANGE, point=True).encode(
        y=alt.Y("kumulatif:Q", title=None, axis=alt.Axis(format="%")),
        tooltip=["Sumbu", alt.Tooltip("kumulatif:Q", format=".1%", title="Kumulatif")],
    )
    st.altair_chart((bars + line).properties(height=220), width="stretch")
    st.caption("Batang = porsi tiap sumbu. Garis oranye = jumlah kumulatif.")

    st.markdown("**Apa arti sumbunya?** Statistik yang paling berpengaruh pada dua sumbu pertama:")
    components = model.pipeline["pca"].components_
    names = [clean_feature_name(c) for c in model.features.columns]
    cols = st.columns(min(2, len(var)))
    for i, col in enumerate(cols):
        loading = pd.Series(components[i], index=names)
        top = loading.reindex(loading.abs().nlargest(6).index).reset_index()
        top.columns = ["Statistik", "bobot"]
        col.markdown(f"**PC{i + 1}** ({var[i]:.0%})")
        col.altair_chart(
            alt.Chart(top)
            .mark_bar()
            .encode(
                x=alt.X("bobot:Q", title="Bobot (arah + / -)"),
                y=alt.Y("Statistik:N", sort=None, title=None),
                color=alt.condition(alt.datum.bobot > 0, alt.value(BLUE), alt.value(ORANGE)),
                tooltip=["Statistik", alt.Tooltip("bobot:Q", format=".2f")],
            )
            .properties(height=170),
            width="stretch",
        )
    st.caption(
        "Tanda + atau - hanya menunjukkan arah; yang penting adalah statistik mana yang bergerak "
        "bersama pada satu sumbu."
    )


def section_choose_k(model: ClusterModel) -> None:
    st.markdown("#### 5. Berapa patok? Memilih jumlah kelompok (k)")
    st.markdown(
        f"Tidak ada jawaban otomatis, jadi tiap k dari {model.cfg.k_min} sampai {model.cfg.k_max} "
        "diuji dengan empat penilaian: **silhouette** (seberapa terpisah kelompok), "
        "**Davies-Bouldin** (seberapa tumpang tindih), **Calinski-Harabasz** (seberapa padat "
        "dan berjarak), dan **stabilitas** (apakah hasilnya sama bila pengacakan awal "
        "diganti). Tiap k diberi peringkat di tiap penilaian, lalu diambil **rata-rata "
        "peringkat terbaik**. Rentangnya dimulai dari lebih dari jumlah posisi (4), supaya "
        "hasilnya tidak sekadar menyalin posisi."
    )
    if model.ranks is None:
        st.info("Model ini dilatih dengan k tetap, jadi tidak ada tabel peringkat.")
        return
    ranks = model.ranks.reset_index()
    ranks["terpilih"] = ranks["k"] == model.k
    st.altair_chart(
        alt.Chart(ranks)
        .mark_bar()
        .encode(
            x=alt.X("k:O", title="Jumlah kelompok (k)", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("avg_rank:Q", title="Rata-rata peringkat (rendah = baik)"),
            color=alt.condition(alt.datum.terpilih, alt.value(ORANGE), alt.value("#b8c4d6")),
            tooltip=["k", alt.Tooltip("avg_rank:Q", format=".2f")],
        )
        .properties(height=200),
        width="stretch",
    )
    st.caption(
        f"Terpilih **k = {model.k}** (oranye). Angka tiap penilaian ada di tab **Evaluasi**."
    )


def section_assign(model: ClusterModel, labels: dict[int, str], name: str) -> None:
    st.markdown("#### 6. KMeans: tiap pemain masuk ke patok terdekat")
    st.markdown(
        """
KMeans menancapkan **k patok (centroid)** di peta, lalu tiap pemain masuk ke patok yang paling
dekat. Patok digeser ke tengah anggotanya, pemain dihitung ulang, dan seterusnya sampai tidak
ada yang berpindah. Proses ini dijalankan berkali-kali dari titik awal acak dan diambil yang
terbaik. Contoh: jarak pemain terpilih ke setiap patok.
"""
    )
    idx = player_index(model, name)
    dist = np.linalg.norm(model.centroids - model.z[idx], axis=1)
    frame = pd.DataFrame(
        {
            "Cluster": [labels[c] for c in range(model.k)],
            "jarak": dist,
            "terdekat": np.arange(model.k) == int(np.argmin(dist)),
        }
    )
    st.altair_chart(
        alt.Chart(frame)
        .mark_bar()
        .encode(
            x=alt.X("jarak:Q", title="Jarak ke centroid (lebih kecil = lebih dekat)"),
            y=alt.Y("Cluster:N", sort=[labels[c] for c in range(model.k)], title=None),
            color=alt.condition(alt.datum.terdekat, alt.value(ORANGE), alt.value("#b8c4d6")),
            tooltip=["Cluster", alt.Tooltip("jarak:Q", format=".2f")],
        )
        .properties(height=30 * model.k + 20),
        width="stretch",
    )
    own = model.cluster_of(name)
    st.success(f"**{name}** masuk ke **{labels[own]}**, patok yang paling dekat.")


def section_read(model: ClusterModel, labels: dict[int, str], name: str) -> None:
    st.markdown("#### 7. Membaca hasilnya")
    st.markdown(
        "Komputer hanya memberi nomor kelompok. Maknanya dibaca dari **statistik yang menonjol "
        "di tiap kelompok**, lalu diberi nama (mis. perebut bola, pencetak gol). Nomornya bisa "
        "berubah antar pelatihan ulang; ringkasan otomatis di bawah yang dipakai membacanya."
    )
    st.dataframe(model.summary(), width="stretch")

    st.markdown(f"**Dua hal lain yang dihitung untuk {name}:**")
    left, right = st.columns(2)
    with left:
        st.markdown("*Pemain dengan gaya paling mirip* (tetangga terdekat di peta)")
        similar = model.similar_players(name, 5).assign(
            cluster=lambda d: d["cluster"].map(labels), kemiripan=lambda d: d["kemiripan"].round(2)
        )
        st.dataframe(similar[["Name", "Position", "cluster", "kemiripan"]], hide_index=True)
    with right:
        st.markdown("*Peluang masuk tiap kelompok* (Gaussian Mixture; hasil bukan kotak kaku)")
        member = model.membership(name).rename("peluang").reset_index()
        member["Cluster"] = member["cluster"].map(labels)
        st.altair_chart(
            alt.Chart(member)
            .mark_bar()
            .encode(
                x=alt.X("peluang:Q", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
                y=alt.Y("Cluster:N", sort=[labels[c] for c in range(model.k)], title=None),
                color=alt.Color("Cluster:N", scale=cluster_scale(labels, model.k), legend=None),
                tooltip=["Cluster", alt.Tooltip("peluang:Q", format=".1%")],
            )
            .properties(height=30 * model.k + 20),
            width="stretch",
        )
    st.caption(
        "Pemain yang peluang tertingginya rendah berada di perbatasan dua gaya; lihat tab "
        "**Pemain hibrida**."
    )


def section_trust(model: ClusterModel) -> None:
    st.markdown("#### 8. Bagaimana kita tahu hasilnya bagus?")
    quality = model.quality()
    st.markdown(
        """
**Perumpamaan: foto kerumunan.** Kalau tiap kelompok berdiri terpisah dengan jarak jelas,
kelompoknya meyakinkan. Kalau berdesakan di perbatasan, pembagiannya lebih tentatif.
"""
    )
    cols = st.columns(3)
    cols[0].metric(
        "Silhouette",
        f"{quality['silhouette']:.2f}",
        help="-1 sampai 1. Di atas 0,5 kelompok jelas; di bawah 0,25 batasnya samar.",
    )
    cols[1].metric("Davies-Bouldin", f"{quality['dbi']:.2f}", help="Lebih kecil lebih baik.")
    cols[2].metric("Sumbu PCA", quality["n_components"])
    st.markdown(
        """
Nilai yang rendah berarti **gaya bermain berupa spektrum**, bukan kotak-kotak terpisah.
Cluster sebaiknya dibaca sebagai kecenderungan. Dua pemeriksaan tambahan ada di tab **Evaluasi**:
uji sensitivitas (apakah hasil bertahan bila keputusan teknis diubah) dan dampak imputasi.
"""
    )


def section_limits() -> None:
    st.markdown("#### Hal yang perlu diingat")
    st.markdown(
        """
- Clustering **tanpa label**: tidak ada jawaban benar untuk dicocokkan, jadi mutunya dinilai dari
  keterpisahan dan kestabilan, bukan akurasi.
- Statistik lanjutan (duel, duel udara, umpan terobosan, dst.) hampir tidak tercatat untuk
  penyerang (89 dari 93 diimputasi dengan nilai tengah). Fitur yang konstan itu ikut memengaruhi
  pemisahan di antara penyerang, jadi bacalah dua kelompok penyerang dengan hati-hati.
- Data adalah potret 24 September 2020 dengan statistik **karier total**, bukan satu musim.
- Pengelompokan hanya menggambarkan kemiripan statistik, **bukan kualitas** pemain.
"""
    )
    with st.expander("Istilah singkat"):
        st.markdown(
            """
- **Per penampilan**: hitungan dibagi jumlah laga.
- **Yeo-Johnson**: transformasi yang meluruskan sebaran data yang miring.
- **PCA**: meringkas banyak statistik menjadi beberapa sumbu utama.
- **KMeans**: membagi pemain ke k kelompok berdasarkan centroid terdekat.
- **Centroid**: titik pusat sebuah kelompok.
- **Silhouette**: ukuran keterpisahan kelompok (-1 sampai 1).
- **Imputasi**: mengisi nilai yang kosong dengan perkiraan.
- **Hibrida**: pemain yang peluang kelompok tertingginya rendah.
"""
        )


def render_flow(model: ClusterModel, labels: dict[int, str]) -> None:
    """Isi tab: seluruh alur dari statistik mentah sampai membaca hasil."""
    section_overview()
    st.divider()
    name = pick_player(model)
    section_data(model)
    st.divider()
    section_per_match(model, name)
    st.divider()
    section_scale(model)
    st.divider()
    section_pca(model)
    st.divider()
    section_choose_k(model)
    st.divider()
    section_assign(model, labels, name)
    st.divider()
    section_read(model, labels, name)
    st.divider()
    section_trust(model)
    st.divider()
    section_limits()
