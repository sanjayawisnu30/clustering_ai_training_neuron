"""Tab "Alur Recommender System": penjelasan bertahap dari data sampai rekomendasi.

Memakai perumpamaan "toko game dengan empat penasihat dan satu manajer", dan semua contohnya
dihitung dari model yang sedang dimuat (bukan angka karangan), kecuali tabel mini di langkah 1
yang memang ilustrasi. Hanya memanggil ``recsys``; tidak ada logika model di sini.
"""

from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from recommender_common import (
    COMPONENT_COLORS,
    default_user,
    show_recommendations,
)
from recsys.config import COMPONENT_LABELS, COMPONENTS
from recsys.service import Explanation, Recommender

LABELS = [COMPONENT_LABELS[c] for c in COMPONENTS]
COLORS = [COMPONENT_COLORS[c] for c in COMPONENTS]
COLOR_SCALE = alt.Scale(domain=LABELS, range=COLORS)

# Perumpamaan tiap komponen: (peran di toko, cara kerja singkat)
ADVISORS: dict[str, tuple[str, str]] = {
    "popularity": (
        "Kasir toko",
        "Tahu game apa yang paling laku. Menyarankan yang dimainkan paling banyak orang, "
        "tanpa peduli selera kamu.",
    ),
    "content": (
        "Pemandu yang kenal ciri game",
        "Melihat game yang paling lama kamu mainkan, lalu menyarankan game dengan ciri mirip "
        "(genre, kategori, tag).",
    ),
    "user_cf": (
        "Teman senasib",
        "Mencari orang yang pola mainnya mirip kamu, lalu meminjam game yang mereka mainkan "
        "dan belum kamu coba.",
    ),
    "item_cf": (
        "Pelayan yang ingat kebiasaan pembeli",
        "'Yang main game ini biasanya juga main game itu'. Menjumlahkan kedekatan dengan setiap "
        "game yang sudah kamu mainkan.",
    ),
}

FLOW_DOT = r"""
digraph G {
  rankdir=TB; bgcolor="transparent"; nodesep=0.35; ranksep=0.42; compound=true;
  node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=13, color="#9aa0a6",
        fillcolor="#f1f3f4", fontcolor="#202124", margin="0.18,0.1"];
  edge [color="#80868b", arrowsize=0.8];

  subgraph cluster_prep {
    label="Persiapan (sekali, saat build)"; fontname="Helvetica"; fontsize=12;
    fontcolor="#80868b"; color="#9aa0a6"; style="dashed";
    data   [label="Catatan main\n(user, game, jam)"];
    clean  [label="Bersihkan & gabung\ndengan katalog game"];
    matrix [label="Tabel user x game\n(berapa jam main)", fillcolor="#e8f0fe"];
    feat   [label="Ciri tiap game\n(genre, tag, kategori)", fillcolor="#e8f0fe"];
    data -> clean; clean -> matrix; clean -> feat;
  }

  subgraph cluster_run {
    label="Saat kamu minta rekomendasi"; fontname="Helvetica"; fontsize=12;
    fontcolor="#80868b"; color="#9aa0a6"; style="dashed";
    hist [label="Riwayat main kamu", fillcolor="#e8f0fe"];
    pop  [label="Kasir\n(Popularitas)", fillcolor="#d2e3fc"];
    con  [label="Pemandu\n(Content-based)", fillcolor="#fde2d6"];
    ucf  [label="Teman senasib\n(User-based CF)", fillcolor="#cdeee1"];
    icf  [label="Pelayan\n(Item-based CF)", fillcolor="#fbeab8"];
    norm [label="Samakan skala (0 sampai 1)"];
    mix  [label="Manajer menggabungkan dengan bobot"];
    drop [label="Coret game yang sudah kamu mainkan"];
    out  [label="Top-N rekomendasi", fillcolor="#fce8e6"];
    {rank=same; pop; con; ucf; icf;}
    hist -> con; hist -> ucf; hist -> icf;
    pop -> norm; con -> norm; ucf -> norm; icf -> norm;
    norm -> mix -> drop -> out;
  }

  matrix -> pop; matrix -> ucf; matrix -> icf; feat -> con;
}
"""


# ----------------------------------------------------------------------------- bantu
def fmt_id(n: float) -> str:
    return f"{n:,.0f}".replace(",", ".")


def pick_user(rec: Recommender) -> int | None:
    """Pilih user contoh yang dipakai di seluruh tab; None bila ID tidak ada di data."""
    key = "flow_user"
    if key not in st.session_state:
        st.session_state[key] = default_user(rec)

    def pick_random() -> None:
        st.session_state[key] = int(np.random.default_rng().choice(rec.user_ids))

    col_input, col_random = st.columns([3, 1], vertical_alignment="bottom")
    user_id = int(
        col_input.number_input(
            "ID user untuk contoh",
            min_value=int(rec.user_ids.min()),
            max_value=int(rec.user_ids.max()),
            step=1,
            key=key,
        )
    )
    col_random.button("Acak user", on_click=pick_random, width="stretch", key="flow_random")
    if not rec.has_user(user_id):
        st.warning(f"User {user_id} tidak ada di data. Coba ID lain atau tekan *Acak user*.")
        return None
    return user_id


def toy_matrix_chart() -> alt.Chart:
    """Ilustrasi mini tabel user x game; kotak abu-abu = belum pernah dimainkan."""
    users = ["Ani", "Budi", "Citra", "Dedi", "Eka"]
    games = ["A (RPG)", "B (Aksi)", "C (Balap)", "D (RPG)", "E (Aksi)"]
    hours = [
        [12, 5, None, None, None],
        [10, None, None, 8, None],
        [None, 7, 20, None, 6],
        [None, None, 15, None, 9],
        [9, None, None, 14, None],
    ]
    rows = [
        {"user": u, "game": g, "jam": h, "label": "" if h is None else str(h)}
        for u, row in zip(users, hours, strict=True)
        for g, h in zip(games, row, strict=True)
    ]
    frame = pd.DataFrame(rows)
    base = alt.Chart(frame).encode(
        x=alt.X(
            "game:N",
            sort=games,
            title=None,
            axis=alt.Axis(labelAngle=0, orient="top", labelOverlap=False),
        ),
        y=alt.Y("user:N", sort=users, title=None),
    )
    filled = (
        base.transform_filter("datum.jam != null")
        .mark_rect()
        .encode(
            color=alt.Color("jam:Q", scale=alt.Scale(range=["#cfe0f7", "#2a78d6"]), legend=None),
            tooltip=["user", "game", alt.Tooltip("jam:Q", title="jam main")],
        )
    )
    empty = base.transform_filter("datum.jam == null").mark_rect(color="#e6e6e6")
    text = base.mark_text(fontSize=13).encode(
        text="label:N",
        color=alt.condition("datum.jam > 11", alt.value("white"), alt.value("#202124")),
    )
    return (empty + filled + text).properties(height=210)


def small_bars(
    names: list[str],
    values: np.ndarray,
    color: str,
    title: str,
    *,
    show_labels: bool,
    fixed_domain: bool,
) -> alt.Chart:
    frame = pd.DataFrame({"game": names, "nilai": np.asarray(values, dtype=float)})
    scale = alt.Scale(domain=[0, 1]) if fixed_domain else alt.Scale(zero=True)
    return (
        alt.Chart(frame, title=title)
        .mark_bar(color=color, size=11)
        .encode(
            x=alt.X("nilai:Q", title=None, scale=scale, axis=alt.Axis(tickCount=3)),
            y=alt.Y(
                "game:N",
                sort=names,
                title=None,
                axis=alt.Axis(labels=show_labels, labelOverlap=False, labelLimit=200),
            ),
            tooltip=["game", alt.Tooltip("nilai:Q", format=".3f")],
        )
        .properties(height=max(150, 27 * len(names)))
    )


def rank_labels(exp: Explanation) -> list[str]:
    return [f"{i + 1}. {name}" for i, name in enumerate(exp.games["name"])]


def contribution_chart(exp: Explanation) -> alt.Chart:
    """Batang bertumpuk: berapa sumbangan tiap penasihat pada skor akhir sebuah game."""
    names = rank_labels(exp)
    long = (
        exp.contribution.assign(game=names)
        .melt(id_vars="game", var_name="penasihat", value_name="sumbangan")
        .assign(urutan=lambda d: d["penasihat"].map({lab: i for i, lab in enumerate(LABELS)}))
    )
    return (
        alt.Chart(long)
        .mark_bar(size=16)
        .encode(
            y=alt.Y(
                "game:N",
                sort=names,
                title=None,
                axis=alt.Axis(labelOverlap=False, labelLimit=220),
            ),
            x=alt.X("sumbangan:Q", title="Skor akhir = jumlah sumbangan para penasihat"),
            color=alt.Color(
                "penasihat:N",
                scale=COLOR_SCALE,
                sort=LABELS,
                legend=alt.Legend(orient="bottom", title="Penasihat"),
            ),
            order=alt.Order("urutan:Q"),
            tooltip=["game", "penasihat", alt.Tooltip("sumbangan:Q", format=".3f")],
        )
        .properties(height=28 * len(names) + 150)
    )


# --------------------------------------------------------------------------- bagian
def section_overview() -> None:
    st.subheader("Alur Recommender System")
    st.markdown(
        """
**Bayangkan sebuah toko game** dengan satu manajer dan empat penasihat. Kamu datang membawa
daftar game yang pernah kamu mainkan. Setiap penasihat memberi saran dengan caranya sendiri.
Manajer lalu menggabungkan saran mereka (penasihat yang lebih dipercaya diberi bobot lebih
besar), mencoret game yang sudah kamu punya, dan menyerahkan daftar akhir.

Bagian ini menelusuri alur itu langkah demi langkah, **memakai data dan model yang sama dengan
tab lainnya**.
"""
    )
    st.graphviz_chart(FLOW_DOT, width="stretch")
    st.caption(
        "Atas: persiapan sekali jalan. Bawah: yang terjadi setiap ada permintaan rekomendasi."
    )


def section_data(rec: Recommender, user_id: int) -> None:
    st.markdown("#### 1. Bahan baku: catatan main")
    st.markdown(
        "Semuanya berawal dari satu tabel: **siapa memainkan game apa, dan berapa jam**. "
        "Inilah satu-satunya yang dilihat sistem tentang selera orang."
    )
    n_cells = rec.n_users * rec.n_items
    cols = st.columns(4)
    cols[0].metric("User", fmt_id(rec.n_users))
    cols[1].metric("Game", fmt_id(rec.n_items))
    cols[2].metric("Catatan main", fmt_id(rec.interactions.nnz))
    cols[3].metric(
        "Kotak yang terisi",
        f"{rec.interactions.nnz / n_cells:.2%}",
        help="Dari semua kombinasi user x game, hanya sebagian kecil yang pernah dimainkan.",
    )
    left, right = st.columns([3, 2])
    with left:
        st.markdown("**Contoh mini** (angka = jam main, kotak abu-abu = belum pernah dimainkan):")
        st.altair_chart(toy_matrix_chart(), width="stretch")
    with right:
        st.markdown(
            """
**Perumpamaan:** buku catatan kasir.

Tabel aslinya jauh lebih besar dan **hampir kosong**: kebanyakan orang hanya mencoba segelintir
game. Tugas sistem adalah menebak isi kotak-kotak kosong itu, atau lebih tepatnya, kotak mana
yang akan paling cocok untuk kamu.
"""
        )
    played = rec.played_games(user_id, top_n=8)
    st.info(
        f"**User contoh ({user_id})** memainkan {rec.history_size(user_id)} game. "
        f"Yang paling lama dimainkan: {', '.join(played)}."
    )


def section_advisors(rec: Recommender, user_id: int) -> None:
    st.markdown("#### 2. Empat penasihat")
    st.markdown(
        "Tiap penasihat memakai **sudut pandang berbeda** dan menghasilkan daftar sarannya "
        "sendiri. Berikut perannya dan saran nyata mereka untuk user contoh:"
    )
    suggestions = rec.recommend_by_component(user_id, top_n=5)
    cols = st.columns(4)
    for col, name in zip(cols, COMPONENTS, strict=True):
        role, how = ADVISORS[name]
        with col, st.container(border=True):
            st.markdown(
                f'<span style="color:{COMPONENT_COLORS[name]}">&#9632;</span> '
                f"**{COMPONENT_LABELS[name]}**",
                unsafe_allow_html=True,
            )
            st.caption(f"*{role}*")
            st.write(how)
            st.markdown("**Sarannya:**")
            for i, game in enumerate(suggestions[COMPONENT_LABELS[name]], start=1):
                st.write(f"{i}. {game}")

    hybrid_names = set(rec.recommend(user_id, top_n=10)["name"])
    wide = rec.recommend_by_component(user_id, top_n=10)
    overlap = {lab: len(hybrid_names & set(names)) for lab, names in wide.items()}
    st.markdown(
        "**Seberapa mirip saran mereka dengan hasil akhir?** Dari 10 rekomendasi akhir, "
        + ", ".join(f"{n} juga disarankan {lab}" for lab, n in overlap.items())
        + ". Tidak ada penasihat yang sendirian menghasilkan daftar akhir; itulah alasan "
        "digabung."
    )


def section_normalize(exp: Explanation) -> None:
    st.markdown("#### 3. Menyamakan skala")
    st.markdown(
        """
Skor tiap penasihat memakai **satuan yang berbeda**: kasir menghitung jumlah pemain (bisa ribuan),
sedangkan pemandu memakai kemiripan 0 sampai 1. Menjumlahkannya langsung seperti menambahkan
kilogram dengan meter. Maka skor setiap penasihat **diubah ke skala 0 sampai 1**: game terbaik
menurut penasihat itu bernilai 1, sisanya proporsional. Contoh untuk 8 game teratas user contoh:
"""
    )
    names = rank_labels(exp)
    for title, table, fixed in (
        ("Skor mentah (satuan berbeda)", exp.raw, False),
        ("Setelah disamakan (0 sampai 1)", exp.normalized, True),
    ):
        st.markdown(f"**{title}**")
        cols = st.columns([2.1, 1, 1, 1])
        for i, (col, name) in enumerate(zip(cols, COMPONENTS, strict=True)):
            col.altair_chart(
                small_bars(
                    names,
                    table[COMPONENT_LABELS[name]].to_numpy(),
                    COMPONENT_COLORS[name],
                    COMPONENT_LABELS[name],
                    show_labels=i == 0,
                    fixed_domain=fixed,
                ),
                width="stretch",
            )


def section_mix(rec: Recommender, user_id: int) -> None:
    st.markdown("#### 4. Manajer menggabungkan (coba sendiri)")
    st.markdown(
        """
Manajer memberi **bobot kepercayaan** pada tiap penasihat. Skor akhir sebuah game adalah
`bobot x skor penasihat`, dijumlahkan untuk keempat penasihat. Bobot model dipilih lewat tuning
pada data validasi (lihat tab Evaluasi). **Ubah bobotnya** dan lihat
bagaimana urutan berubah:
"""
    )
    defaults = rec.weights
    for i, value in enumerate(defaults):
        st.session_state.setdefault(f"flow_w{i}", int(value))

    def reset_weights() -> None:
        for i, value in enumerate(defaults):
            st.session_state[f"flow_w{i}"] = int(value)

    cols = st.columns([1, 1, 1, 1, 1], vertical_alignment="bottom")
    weights = [
        cols[i].slider(LABELS[i], min_value=0, max_value=5, key=f"flow_w{i}") for i in range(4)
    ]
    cols[4].button("Kembalikan bobot model", on_click=reset_weights, width="stretch")
    if sum(weights) == 0:
        st.warning("Semua bobot nol: manajer tidak punya dasar untuk memilih. Naikkan satu bobot.")
        return

    custom = rec.explain(user_id, top_n=10, weights=weights)
    official = rec.explain(user_id, top_n=50)
    official_rank = {name: i + 1 for i, name in enumerate(official.games["name"])}

    st.altair_chart(contribution_chart(custom), width="stretch")

    rows = []
    for new_rank, (name, score) in enumerate(
        zip(custom.games["name"], custom.score, strict=True), start=1
    ):
        old = official_rank.get(name)
        if old is None:
            change = "baru (di luar 50 besar model)"
        elif old == new_rank:
            change = "tetap"
        else:
            change = f"naik {old - new_rank}" if old > new_rank else f"turun {new_rank - old}"
        rows.append(
            {
                "Peringkat": new_rank,
                "Game": name,
                "Skor": round(float(score), 3),
                "Peringkat di model": old if old is not None else ">50",
                "Perubahan": change,
            }
        )
    table = pd.DataFrame(rows)
    st.dataframe(table, hide_index=True, width="stretch")
    if tuple(weights) == defaults:
        st.caption("Bobot sama dengan model, jadi urutan ini adalah hasil rekomendasi resmi.")
    with st.expander("Lihat angka sumbangan tiap penasihat"):
        numbers = custom.contribution.round(3)
        numbers.insert(0, "Game", rank_labels(custom))
        st.dataframe(numbers, hide_index=True, width="stretch")


def section_result(rec: Recommender, user_id: int) -> None:
    st.markdown("#### 5. Coret yang sudah dimainkan, lalu hasil akhir")
    st.markdown(
        """
Terakhir, **game yang sudah kamu mainkan dicoret** (skornya dijadikan 0). Tanpa langkah ini,
rekomendasi nomor satu sering kali adalah game favoritmu sendiri, yang tentu tidak berguna.
Sisanya diurutkan dari skor tertinggi, dan **N teratas** menjadi daftar rekomendasi:
"""
    )
    show_recommendations(rec.recommend(user_id, top_n=10))
    st.caption(
        "Kolom *Dorongan utama* menunjukkan penasihat yang paling banyak menyumbang skor game itu."
    )


def section_evaluation() -> None:
    st.markdown("#### 6. Bagaimana kita tahu hasilnya bagus?")
    st.markdown(
        """
**Perumpamaan: ujian dengan jawaban yang disembunyikan.** Untuk sebagian user, beberapa game
yang sebenarnya mereka mainkan **disembunyikan** dari sistem. Sistem hanya melihat sisanya, lalu
diminta merekomendasikan. Kalau game yang disembunyikan muncul di daftar, sistem "menjawab benar".
"""
    )
    cols = st.columns(3)
    with cols[0], st.container(border=True):
        st.markdown("**Yang dilihat sistem**")
        st.badge("Game A", color="blue")
        st.badge("Game B", color="blue")
        st.badge("Game C", color="blue")
    with cols[1], st.container(border=True):
        st.markdown("**Disembunyikan (kunci jawaban)**")
        st.badge("Game X", color="orange")
        st.badge("Game Y", color="orange")
    with cols[2], st.container(border=True):
        st.markdown("**Saran sistem**")
        st.markdown("1. Game P  \n2. **Game X** (benar)  \n3. Game Q  \n4. Game R  \n5. Game S")
    st.markdown(
        """
Ukurannya antara lain: **HitRate** (berapa persen user yang minimal satu jawabannya tertebak),
**NDCG** (jawaban yang muncul lebih di atas bernilai lebih tinggi), dan **Coverage** (berapa
banyak game berbeda yang pernah disarankan, supaya sistem tidak hanya menyodorkan yang populer).
"""
    )
    st.caption("Hasil evaluasi lengkap (dengan grafik) ada di tab **Evaluasi**.")


def section_limits() -> None:
    st.markdown("#### Hal yang perlu diingat")
    st.markdown(
        """
- Sistem hanya tahu **apa yang dimainkan**, bukan apakah orangnya suka. Jam main dipakai sebagai
  perkiraan minat.
- Kebanyakan user di data hanya punya **1 sampai 2 game**; evaluasi hanya mencakup user dengan
  minimal 3 game, jadi kualitas untuk user baru belum terukur.
- Data adalah sampel kecil dari Steam, dan pencocokan nama game antar dataset hanya sekitar 77%.
- User baru yang hanya memilih game favorit diperlakukan seperti user dengan riwayat sebanyak
  pilihannya; tanpa pilihan, hasilnya hanya popularitas.
"""
    )
    with st.expander("Istilah singkat"):
        st.markdown(
            """
- **Hybrid**: gabungan beberapa cara merekomendasikan menjadi satu.
- **Content-based**: berdasarkan ciri game (genre, tag).
- **Collaborative filtering (CF)**: berdasarkan pola main banyak user.
- **Normalisasi**: menyamakan skala beberapa skor agar bisa dijumlahkan.
- **Bobot**: seberapa besar pengaruh sebuah penasihat pada skor akhir.
- **Cold start**: kondisi saat belum ada riwayat sama sekali.
"""
        )


def render_flow(rec: Recommender) -> None:
    """Isi tab: seluruh alur dari data sampai evaluasi."""
    section_overview()
    st.divider()
    user_id = pick_user(rec)
    if user_id is None:
        return
    section_data(rec, user_id)
    st.divider()
    section_advisors(rec, user_id)
    st.divider()
    section_normalize(rec.explain(user_id, top_n=8))
    st.divider()
    section_mix(rec, user_id)
    st.divider()
    section_result(rec, user_id)
    st.divider()
    section_evaluation()
    st.divider()
    section_limits()
