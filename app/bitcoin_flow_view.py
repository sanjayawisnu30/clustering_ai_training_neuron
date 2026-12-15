"""Tab "Alur Bitcoin LSTM": penjelasan bertahap dari data harga sampai prediksi dan backtest.

Semua angka contoh dihitung dari laporan yang sedang dimuat (bukan angka karangan). Hanya memanggil
``btclstm``; tidak ada logika model di sini.
"""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from bitcoin_common import BLUE, GRAY
from btclstm.config import FEATURES
from btclstm.service import BtcReport

FLOW_DOT = r"""
digraph G {
  rankdir=TB; bgcolor="transparent"; nodesep=0.35; ranksep=0.42; compound=true;
  node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=13, color="#9aa0a6",
        fillcolor="#f1f3f4", fontcolor="#202124", margin="0.18,0.1"];
  edge [color="#80868b", arrowsize=0.8];

  subgraph cluster_prep {
    label="Menyiapkan bahan"; fontname="Helvetica"; fontsize=12;
    fontcolor="#80868b"; color="#9aa0a6"; style="dashed";
    raw   [label="Harga harian BTC-USD\n(OHLC + volume)"];
    feat  [label="Fitur dari informasi\nsampai hari ini", fillcolor="#e8f0fe"];
    targ  [label="Target: log-return kumulatif\n1..7 hari ke depan", fillcolor="#e8f0fe"];
    raw -> feat; raw -> targ;
  }

  subgraph cluster_eval {
    label="Evaluasi tanpa kebocoran"; fontname="Helvetica"; fontsize=12;
    fontcolor="#80868b"; color="#9aa0a6"; style="dashed";
    split [label="Split kronologis + embargo\n(walk-forward + holdout)", fillcolor="#d2e3fc"];
    tune  [label="Tuning Optuna\n(hanya fold dev)", fillcolor="#fde2d6"];
    seeds [label="Latih ulang tiap fold\ndengan beberapa seed", fillcolor="#cdeee1"];
    split -> tune -> seeds;
  }

  lstm [label="LSTM -> kuantil 5/25/50/75/95%\nuntuk tiap horizon", fillcolor="#fbeab8"];
  out  [label="Skill vs baseline, kalibrasi,\nbacktest, prediksi 7 hari", fillcolor="#fce8e6"];
  feat -> split; targ -> split;
  seeds -> lstm [style=dashed];
  lstm -> out;
}
"""


def _date(report: BtcReport, index: int) -> str:
    return str(pd.Timestamp(report.prices["Date"].iloc[index]).date())


def split_timeline(report: BtcReport) -> alt.Chart:
    """Garis waktu: data train (abu-abu) dan periode test (biru) tiap fold dan holdout."""
    rows = []
    embargo = report.cfg.embargo
    for seg in report.segments:
        rows.append(
            {
                "Segmen": seg.name,
                "Bagian": "Train + validation",
                "awal": report.prices["Date"].iloc[0],
                "akhir": report.prices["Date"].iloc[seg.start - embargo - 1],
            }
        )
        rows.append(
            {
                "Segmen": seg.name,
                "Bagian": "Test",
                "awal": report.prices["Date"].iloc[seg.start],
                "akhir": report.prices["Date"].iloc[seg.end],
            }
        )
    frame = pd.DataFrame(rows)
    order = [s.name for s in report.segments]
    return (
        alt.Chart(frame)
        .mark_bar(height=16)
        .encode(
            x=alt.X("awal:T", title=None),
            x2="akhir:T",
            y=alt.Y("Segmen:N", sort=order, title=None),
            color=alt.Color(
                "Bagian:N",
                scale=alt.Scale(domain=["Train + validation", "Test"], range=[GRAY, BLUE]),
            ),
            tooltip=["Segmen", "Bagian", "awal:T", "akhir:T"],
        )
        .properties(height=30 * len(order) + 30)
    )


def render_flow(report: BtcReport) -> None:
    cfg, params = report.cfg, report.params
    st.subheader("Alur Bitcoin LSTM")
    st.write(
        "Dari harga harian sampai sebaran harga 7 hari ke depan. Setiap langkah di bawah memakai "
        "angka dari model yang sedang dimuat."
    )
    st.graphviz_chart(FLOW_DOT, width="stretch")

    n_rows = len(report.prices)
    with st.expander("1. Bahan baku: harga harian", expanded=True):
        st.markdown(
            f"Data berisi **{n_rows:,} hari** harga BTC-USD "
            f"({_date(report, 0)} sampai {_date(report, n_rows - 1)}). Baris header tambahan dari "
            "yfinance dibuang, tipe data dirapikan, dan data diurutkan menurut tanggal."
        )

    with st.expander("2. Fitur dan target", expanded=True):
        st.markdown(
            "Harga Bitcoin naik berkali-kali lipat, jadi model belajar dari **perubahan** harga "
            "(log-return), bukan harga mentah. Fitur dihitung hanya dari informasi sampai hari "
            "ini:\n\n"
            "- `ret`: log-return Close\n"
            "- `range`: (High - Low) / Close, ukuran volatilitas harian\n"
            "- `body`: (Close - Open) / Open, arah dan besar candle\n"
            "- `vol_chg`: perubahan log volume\n\n"
            f"Target: log-return kumulatif dari hari ini ke 1, 2, ..., {cfg.horizon} hari ke "
            "depan. "
            "Harga diperoleh kembali dengan `Close(t) x exp(prediksi)`."
        )
        st.caption(f"Fitur yang dipakai: {', '.join(FEATURES)}.")

    with st.expander("3. Walk-forward, holdout, dan embargo", expanded=True):
        st.markdown(
            f"Data dibagi **berurutan** (tanpa shuffle). {cfg.n_folds} fold walk-forward bergeser "
            f"maju; 10% data paling akhir menjadi **holdout** yang tidak dipakai saat tuning. "
            f"Di antara train, validation, dan test ada jeda **{cfg.embargo} hari (embargo)** "
            "karena target multi-hari memakai harga beberapa hari ke depan. Scaler di-fit hanya "
            "dari data train tiap fold."
        )
        st.altair_chart(split_timeline(report), width="stretch")

    with st.expander("4. Model: LSTM kuantil", expanded=True):
        st.markdown(
            f"LSTM {params.n_layers} layer x {params.units} unit melihat **{params.time_steps} "
            f"hari** terakhir, lalu mengeluarkan kuantil (5/25/50/75/95%) untuk tiap horizon "
            f"1..{cfg.horizon}. Dilatih dengan *pinball loss*, yang membuat tiap kuantil belajar "
            "menjadi batas yang benar: nilai aktual harus berada di bawah P05 sekitar 5% waktu, "
            "di bawah P50 sekitar 50% waktu, dan seterusnya."
        )
        st.caption(
            "Hyperparameter dicari dengan Optuna pada fold walk-forward terbaru di wilayah dev, "
            "tanpa menyentuh holdout."
        )

    with st.expander("5. Multi-seed dan ensemble", expanded=True):
        holdout = report.holdout
        st.markdown(
            f"Satu pelatihan LSTM bisa berbeda dari pelatihan lain karena inisialisasi acak. "
            f"Karena itu tiap fold dilatih ulang dengan beberapa seed (holdout: {holdout.n_seeds} "
            f"seed). Prediksi digabung menjadi **ensemble** (rata-rata kuantil) dan variasi antar "
            f"seed dilaporkan (tab Evaluasi)."
        )

    with st.expander("6. Evaluasi", expanded=True):
        ens = report.horizon_table("Holdout")
        st.markdown(
            "Tiga pertanyaan diajukan pada hasil out-of-sample:\n\n"
            "1. **Skill**: apakah kuantil model lebih baik daripada kuantil historis konstan?\n"
            "2. **Kalibrasi**: seberapa sering nilai aktual jatuh di dalam interval 90% dan 50%?\n"
            '3. **Akurasi median**: apakah lebih baik daripada "harga besok = harga hari ini"?\n\n'
            f"Pada holdout, skill rata-rata lintas horizon adalah **{ens['skill'].mean():+.3f}**, "
            f"cakupan interval 90% **{ens['cov90'].mean():.0%}**, dan MAE median/naif pada horizon "
            f"1 **{ens.loc[1, 'mae_ratio']:.3f}**."
        )

    with st.expander("7. Prediksi ke depan dan backtest", expanded=True):
        fc = report.forecast
        st.markdown(
            f"Ensemble akhir dilatih pada seluruh data lalu dipakai pada jendela terbaru "
            f"({fc.last_date.date()}, harga ${fc.last_close:,.0f}). Peluang harga naik diturunkan "
            "dari kuantil dengan interpolasi CDF di titik 0. Backtest membeli bila peluang naik "
            "besok lebih dari ambang, dengan biaya transaksi, lalu dibandingkan dengan buy and "
            "hold."
        )
        st.caption(
            "Hasilnya bukan saran investasi: return harian Bitcoin sangat sulit diprediksi, dan "
            "nilai utama model ini ada pada estimasi ketidakpastian."
        )
