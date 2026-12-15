"""Halaman Bitcoin LSTM untuk hub ML.

Halaman ini hanya memanggil paket ``btclstm`` (folder ``bitcoin-lstm/``); tidak ada logika model di
sini. Semua angka berasal dari artifact yang dibangun ``btclstm build``.

Variabel lingkungan opsional:
    BTCLSTM_ROOT  folder berisi ``dataset/`` dan ``artifacts/`` (bawaan: bitcoin-lstm/)
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # agar `bitcoin_common` terimpor

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from bitcoin_common import BLUE, GRAY, GREEN, ORANGE, build_controls, ensure_report, get_paths
from bitcoin_flow_view import render_flow
from btclstm import eda
from btclstm.config import Paths
from btclstm.service import ALL_OOS, BUY_HOLD, STRATEGY, BtcReport, quantile_label

USD = "{:,.0f}"


# ------------------------------------------------------------------------------ bantu
def pct(value: float, digits: int = 1) -> str:
    return f"{value * 100:.{digits}f}%"


def line_scale(log: bool) -> alt.Scale:
    return alt.Scale(type="log" if log else "linear", zero=False)


# ------------------------------------------------------------------------------ sidebar
def sidebar(report: BtcReport, paths: Paths) -> None:
    with st.sidebar:
        st.header("Model")
        fc = report.forecast
        col_a, col_b = st.columns(2)
        col_a.metric("Data sampai", str(fc.last_date.date()))
        col_b.metric("Harga terakhir", f"${fc.last_close:,.0f}")
        col_a.metric("Horizon", f"{report.cfg.horizon} hari")
        col_b.metric("Seed ensemble", fc.n_seeds)
        p = report.params
        st.caption(
            f"LSTM {p.n_layers} layer x {p.units} unit, jendela {p.time_steps} hari, "
            f"dropout {p.dropout:.2f}, lr {p.lr:.4f}, batch {p.batch_size}."
        )
        st.caption("Keluaran: kuantil 5/25/50/75/95% log-return kumulatif 1 sampai 7 hari.")
        if report.cfg.is_quick:
            st.warning(
                "Artifact ini dibangun dengan **mode cepat** (demo): epoch, seed, dan trial "
                "minimal. Bangun dengan `btclstm build` untuk hasil akhir."
            )
        created = report.metadata.get("created_at")
        if created:
            st.caption(f"Artifact dibuat: {created}")
        with st.expander("Pengelolaan"):
            build_controls(paths, "sidebar")


# ---------------------------------------------------------------------------- tab EDA
def tab_eda(report: BtcReport) -> None:
    prices = report.prices
    st.subheader("Data dan EDA")
    quality = eda.quality_report(prices)
    col = st.columns(4)
    col[0].metric("Baris data", f"{quality['Jumlah baris']:,}")
    col[1].metric("Mulai", str(quality["Tanggal awal"]))
    col[2].metric("Sampai", str(quality["Tanggal akhir"]))
    problems = int(
        quality[
            [
                "Nilai kosong (total)",
                "Tanggal duplikat",
                "Tanggal hilang (gap harian)",
                "Baris OHLC tidak konsisten",
            ]
        ].sum()
    )
    col[3].metric("Masalah data", problems)
    with st.expander("Hasil pengecekan kualitas data"):
        st.dataframe(quality.astype(str).to_frame(), width="stretch")

    st.markdown("#### Pergerakan harga dan volume")
    log_scale = (
        st.radio("Skala harga", ["Log", "Linear"], horizontal=True, key="eda_scale") == "Log"
    )
    price_chart = (
        alt.Chart(prices)
        .mark_line(color=BLUE)
        .encode(
            x=alt.X("Date:T", title=None),
            y=alt.Y("Close:Q", scale=line_scale(log_scale), title="Close (USD)"),
            tooltip=["Date:T", alt.Tooltip("Close:Q", format=",.0f")],
        )
        .properties(height=300)
        .interactive()
    )
    volume_chart = (
        alt.Chart(prices)
        .mark_area(color=GRAY, opacity=0.5)
        .encode(
            x=alt.X("Date:T", title=None),
            y=alt.Y("Volume:Q", scale=alt.Scale(type="log"), title="Volume (log)"),
        )
        .properties(height=120)
    )
    st.altair_chart(price_chart, width="stretch")
    st.altair_chart(volume_chart, width="stretch")
    st.caption(
        "Skala log memperlihatkan perubahan persentase secara setara: kenaikan awal tidak "
        "tenggelam oleh harga yang tinggi di tahun-tahun terakhir."
    )

    st.markdown("#### Tren dan volatilitas")
    trend = eda.trend_volatility(prices)
    ma_long = trend.melt(
        id_vars="Date", value_vars=["Close", "MA 50", "MA 200"], var_name="Seri", value_name="USD"
    ).dropna()
    ma_chart = (
        alt.Chart(ma_long)
        .mark_line()
        .encode(
            x=alt.X("Date:T", title=None),
            y=alt.Y("USD:Q", scale=alt.Scale(type="log", zero=False), title="USD (log)"),
            color=alt.Color(
                "Seri:N",
                scale=alt.Scale(domain=["Close", "MA 50", "MA 200"], range=[GRAY, BLUE, ORANGE]),
            ),
        )
        .properties(height=240)
        .interactive()
    )
    vol_chart = (
        alt.Chart(trend.dropna(subset=["Volatilitas 30h"]))
        .mark_line(color=ORANGE)
        .encode(
            x=alt.X("Date:T", title=None),
            y=alt.Y("Volatilitas 30h:Q", title="Std log-return 30 hari"),
        )
        .properties(height=140)
    )
    st.altair_chart(ma_chart, width="stretch")
    st.altair_chart(vol_chart, width="stretch")

    st.markdown("#### Distribusi return harian")
    ret = eda.log_returns(prices).dropna().rename("Log-return").to_frame()
    stats = eda.return_stats(prices)
    left, right = st.columns([2, 1])
    left.altair_chart(
        alt.Chart(ret)
        .mark_bar(color=BLUE)
        .encode(
            x=alt.X("Log-return:Q", bin=alt.Bin(maxbins=80), title="Log-return harian"),
            y=alt.Y("count():Q", title="Frekuensi"),
        )
        .properties(height=260),
        width="stretch",
    )
    right.dataframe(stats.round(4).to_frame(), width="stretch")
    st.caption(
        f"Kurtosis {stats['Kurtosis (excess)']:.1f} jauh di atas 0: ekor tebal, lonjakan dan "
        "penurunan ekstrem jauh lebih sering daripada distribusi normal."
    )
    extreme = eda.extreme_days(prices)
    st.dataframe(
        extreme,
        hide_index=True,
        width="stretch",
        column_config={
            "Date": st.column_config.DateColumn("Tanggal"),
            "Close": st.column_config.NumberColumn("Close", format="$%.0f"),
            "Return": st.column_config.NumberColumn("Log-return", format="%.3f"),
        },
    )

    st.markdown("#### Korelasi dan autokorelasi")
    corr = eda.ohlcv_correlation(prices).reset_index(names="a").melt("a", var_name="b")
    heat = alt.Chart(corr).encode(x=alt.X("a:N", title=None), y=alt.Y("b:N", title=None))
    heatmap = heat.mark_rect().encode(
        color=alt.Color("value:Q", scale=alt.Scale(scheme="blues", domain=[0, 1]), title="Korelasi")
    ) + heat.mark_text(fontSize=11).encode(text=alt.Text("value:Q", format=".2f"))
    acf = eda.autocorrelation(prices).melt("lag", var_name="Seri", value_name="Autokorelasi")
    acf_chart = (
        alt.Chart(acf)
        .mark_bar()
        .encode(
            x=alt.X("lag:O", title="Lag (hari)"),
            y="Autokorelasi:Q",
            xOffset="Seri:N",
            color=alt.Color(
                "Seri:N",
                scale=alt.Scale(
                    domain=["Harga Close", "Log-return", "|Log-return|"],
                    range=[GRAY, BLUE, ORANGE],
                ),
            ),
        )
        .properties(height=260)
    )
    left, right = st.columns([1, 1.6])
    left.altair_chart(heatmap.properties(height=260), width="stretch")
    right.altair_chart(acf_chart, width="stretch")
    st.caption(
        "Harga hampir identik antar kolom OHLC dan sangat berkorelasi dengan harga kemarin, "
        "sedangkan return hampir tidak berkorelasi dengan return kemarin. Itu sebabnya model "
        'memakai log-return dan dibandingkan dengan baseline "harga tetap".'
    )


# ----------------------------------------------------------------------- tab prediksi
def forecast_chart(report: BtcReport, history_days: int) -> alt.Chart:
    fc = report.forecast
    q = report.quantiles
    hist = report.prices[["Date", "Close"]].tail(history_days)
    prices = fc.last_close * np.exp(fc.q)
    dates = pd.date_range(fc.last_date + pd.Timedelta(days=1), periods=fc.horizon)
    labels = [quantile_label(x) for x in q]
    frame = pd.DataFrame(prices, columns=labels)
    frame.insert(0, "Date", dates)
    origin = pd.DataFrame([[fc.last_date, *([fc.last_close] * len(q))]], columns=["Date", *labels])
    frame = pd.concat([origin, frame], ignore_index=True)
    x = alt.X("Date:T", title=None)
    band90 = (
        alt.Chart(frame)
        .mark_area(color=BLUE, opacity=0.18)
        .encode(x=x, y=alt.Y("P05:Q", scale=alt.Scale(zero=False), title="Harga (USD)"), y2="P95:Q")
    )
    band50 = alt.Chart(frame).mark_area(color=BLUE, opacity=0.3).encode(x=x, y="P25:Q", y2="P75:Q")
    median = alt.Chart(frame).mark_line(color=BLUE, point=True).encode(x=x, y="P50:Q")
    history = (
        alt.Chart(hist)
        .mark_line(color="black")
        .encode(x=x, y=alt.Y("Close:Q", scale=alt.Scale(zero=False)))
    )
    return (history + band90 + band50 + median).properties(height=380).interactive()


def tab_forecast(report: BtcReport) -> None:
    fc = report.forecast
    frame = report.forecast_frame()
    st.subheader(f"Prediksi {fc.horizon} hari ke depan")
    st.write(
        "Bukan satu angka, melainkan **sebaran kemungkinan**: median, interval 50% (P25-P75), "
        "dan interval 90% (P05-P95). Semakin jauh horizonnya, semakin lebar interval."
    )
    horizon = st.slider("Horizon (hari)", 1, fc.horizon, fc.horizon, key="fc_horizon")
    row = frame.iloc[horizon - 1]
    col = st.columns(4)
    col[0].metric("Harga terakhir", f"${fc.last_close:,.0f}")
    col[1].metric(
        f"Median hari ke-{horizon}",
        f"${row['P50']:,.0f}",
        delta=f"{(row['P50'] / fc.last_close - 1) * 100:+.1f}%",
    )
    col[2].metric("Interval 90%", f"${row['P05']:,.0f} - ${row['P95']:,.0f}")
    col[3].metric("P(naik vs hari ini)", pct(row["P(naik)"], 0))

    history_days = st.slider("Riwayat yang ditampilkan (hari)", 30, 365, 90, key="fc_history")
    st.altair_chart(forecast_chart(report, history_days), width="stretch")
    shown = frame.reset_index()
    st.dataframe(
        shown,
        hide_index=True,
        width="stretch",
        column_config={
            "Tanggal": st.column_config.DateColumn("Tanggal"),
            **{
                c: st.column_config.NumberColumn(c, format="$%.0f")
                for c in shown.columns
                if c.startswith("P") and c != "P(naik)"
            },
            "P(naik)": st.column_config.ProgressColumn(
                "P(naik)", min_value=0.0, max_value=1.0, format="%.2f"
            ),
        },
    )
    holdout = report.horizon_table("Holdout")
    st.caption(
        f"Pada holdout, interval 90% berisi nilai aktual {pct(holdout['cov90'].mean(), 0)} dari "
        f"waktu (target 90%) dan interval 50% {pct(holdout['cov50'].mean(), 0)} (target 50%). "
        "Prediksi arah praktis setara tebakan acak (lihat tab Evaluasi): gunakan sebagai gambaran "
        "ketidakpastian, bukan sinyal beli atau jual."
    )


# --------------------------------------------------------------------------- tab evaluasi
def horizon_charts(table: pd.DataFrame) -> None:
    frame = table.reset_index()
    base = alt.Chart(frame).encode(
        x=alt.X("horizon:O", title="Horizon (hari)", axis=alt.Axis(labelAngle=0))
    )
    skill = (
        base.mark_bar(color=BLUE)
        .encode(
            y=alt.Y("skill:Q", title="Skill (> 0 = lebih baik dari baseline)"),
            tooltip=["horizon", alt.Tooltip("skill:Q", format=".3f")],
        )
        .properties(height=220, title="Skill pinball vs kuantil historis")
    )
    zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color="black").encode(y="y:Q")
    cov = frame.melt(
        "horizon", value_vars=["cov90", "cov50"], var_name="Interval", value_name="Cakupan"
    )
    cov["Interval"] = cov["Interval"].map({"cov90": "90%", "cov50": "50%"})
    targets = pd.DataFrame({"Cakupan": [0.9, 0.5]})
    coverage = alt.Chart(cov).mark_line(point=True).encode(
        x=alt.X("horizon:O", title="Horizon (hari)", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("Cakupan:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
        color=alt.Color("Interval:N", scale=alt.Scale(range=[BLUE, ORANGE])),
    ) + alt.Chart(targets).mark_rule(strokeDash=[4, 4], color=GRAY).encode(y="Cakupan:Q")
    mae = (
        base.mark_bar(color=GREEN)
        .encode(
            y=alt.Y("mae_ratio:Q", title="MAE median / MAE harga tetap"),
            tooltip=["horizon", alt.Tooltip("mae_ratio:Q", format=".3f")],
        )
        .properties(height=220, title="Akurasi median (< 1 lebih baik)")
    )
    one = alt.Chart(pd.DataFrame({"y": [1]})).mark_rule(color="black").encode(y="y:Q")
    a, b, c = st.columns(3)
    a.altair_chart(skill + zero, width="stretch")
    b.altair_chart(coverage.properties(height=220, title="Kalibrasi interval"), width="stretch")
    c.altair_chart(mae + one, width="stretch")


def tab_evaluation(report: BtcReport) -> None:
    st.subheader("Evaluasi walk-forward dan holdout")
    st.markdown(
        """
- **Walk-forward (WF1..)**: model dilatih pada data sebelum periode test, lalu periode test bergeser
  maju; tiap fold dilatih ulang dengan beberapa seed.
- **Holdout**: 10% data paling akhir, tidak dipakai untuk tuning apa pun, sehingga paling jujur.
- **Skill** > 0 berarti kuantil model lebih baik daripada kuantil historis konstan; sekitar 0
  berarti model tidak menambah informasi di luar sebaran historis.
"""
    )
    summary = report.summary_table()
    st.dataframe(
        summary,
        width="stretch",
        column_config={
            "Skill per seed (rata2)": st.column_config.NumberColumn(format="%+.3f"),
            "Skill per seed (std)": st.column_config.NumberColumn(format="%.3f"),
            "Skill ensemble": st.column_config.NumberColumn(format="%+.3f"),
            "Skill h=1": st.column_config.NumberColumn(format="%+.3f"),
            f"Skill h={report.cfg.horizon}": st.column_config.NumberColumn(format="%+.3f"),
            "Cov90": st.column_config.NumberColumn(format="%.2f", help="Target 0,90"),
            "Cov50": st.column_config.NumberColumn(format="%.2f", help="Target 0,50"),
            "MAE/naif h=1": st.column_config.NumberColumn(format="%.3f", help="< 1 lebih baik"),
            "Arah benar h=1": st.column_config.NumberColumn(format="%.3f", help="Acak = 0,50"),
        },
    )
    seg_frame = summary.reset_index()
    seg_frame["lo"] = seg_frame["Skill per seed (rata2)"] - seg_frame["Skill per seed (std)"]
    seg_frame["hi"] = seg_frame["Skill per seed (rata2)"] + seg_frame["Skill per seed (std)"]
    bars = (
        alt.Chart(seg_frame)
        .mark_bar(color=BLUE)
        .encode(
            x=alt.X("Segmen:N", sort=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Skill per seed (rata2):Q", title="Skill rata-rata (+/- std antar seed)"),
            tooltip=["Segmen", alt.Tooltip("Skill per seed (rata2):Q", format="+.3f")],
        )
    )
    err = (
        alt.Chart(seg_frame)
        .mark_errorbar(color="black")
        .encode(x=alt.X("Segmen:N", sort=None), y=alt.Y("lo:Q", title=""), y2="hi:Q")
    )
    zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color="black").encode(y="y:Q")
    st.altair_chart((bars + err + zero).properties(height=240), width="stretch")

    st.markdown("#### Detail per horizon")
    name = st.selectbox(
        "Segmen", report.segment_names, index=len(report.segment_names) - 1, key="eval_segment"
    )
    horizon_charts(report.horizon_table(name))

    st.markdown("#### Prediksi 1 hari ke depan vs aktual")
    fan = report.fan_1d(name)
    x = alt.X("Date:T", title=None)
    layers = (
        alt.Chart(fan)
        .mark_area(color=BLUE, opacity=0.18)
        .encode(x=x, y=alt.Y("P05:Q", scale=alt.Scale(zero=False), title="Harga (USD)"), y2="P95:Q")
        + alt.Chart(fan).mark_area(color=BLUE, opacity=0.3).encode(x=x, y="P25:Q", y2="P75:Q")
        + alt.Chart(fan).mark_line(color=BLUE).encode(x=x, y="P50:Q")
        + alt.Chart(fan)
        .mark_line(color="black", strokeWidth=1.2)
        .encode(x=x, y="Aktual:Q", tooltip=["Date:T", alt.Tooltip("Aktual:Q", format=",.0f")])
    )
    st.altair_chart(layers.properties(height=340).interactive(), width="stretch")
    st.caption("Garis hitam = harga aktual; biru = median prediksi; area = interval 50% dan 90%.")

    st.markdown("#### Prediksi 7 hari dari satu titik asal")
    seg = report.segment(name)
    dates = [str(pd.Timestamp(d).date()) for d in seg.dates]
    origin = st.select_slider(
        "Tanggal asal prediksi", options=dates, value=dates[-1], key="eval_origin"
    )
    path = report.path_forecast(name, dates.index(origin))
    px = alt.X("Hari:Q", axis=alt.Axis(tickMinStep=1), title="Hari ke depan")
    q = quantile_label
    levels = report.quantiles
    path_layers = (
        alt.Chart(path)
        .mark_area(color=BLUE, opacity=0.18)
        .encode(
            x=px,
            y=alt.Y(f"{q(levels[0])}:Q", scale=alt.Scale(zero=False), title="Harga (USD)"),
            y2=f"{q(levels[-1])}:Q",
        )
        + alt.Chart(path)
        .mark_area(color=BLUE, opacity=0.3)
        .encode(x=px, y=f"{q(levels[1])}:Q", y2=f"{q(levels[-2])}:Q")
        + alt.Chart(path).mark_line(color=BLUE, point=True).encode(x=px, y=f"{q(0.5)}:Q")
        + alt.Chart(path).mark_line(color="black", point=True).encode(x=px, y="Aktual:Q")
    )
    st.altair_chart(path_layers.properties(height=300), width="stretch")

    if report.tuning is not None and len(report.tuning):
        with st.expander("Hasil tuning hyperparameter (Optuna)"):
            st.dataframe(
                report.tuning.sort_values("value").head(10).round(4),
                hide_index=True,
                width="stretch",
            )
            st.caption(
                "value = rata-rata pinball loss pada fold walk-forward terbaru "
                "(lebih kecil lebih baik)."
            )


# ----------------------------------------------------------------------------- tab backtest
def tab_backtest(report: BtcReport) -> None:
    st.subheader("Backtest strategi sederhana")
    st.write(
        "Aturan: **beli (long) jika peluang naik besok > ambang, selain itu tunai**. Peluang naik "
        "diturunkan dari kuantil horizon 1. Memakai prediksi out-of-sample dari semua fold dan "
        "holdout, dengan biaya transaksi pada setiap perubahan posisi. Pembanding: buy and hold."
    )
    col_a, col_b, col_c = st.columns(3)
    tau = col_a.slider("Ambang P(naik)", 0.40, 0.70, 0.50, 0.01, key="bt_tau")
    fee = (
        col_b.slider(
            "Biaya per perubahan posisi (%)", 0.0, 1.0, report.cfg.fee * 100, 0.05, key="bt_fee"
        )
        / 100
    )
    segment = col_c.selectbox(
        "Segmen untuk grafik", [ALL_OOS, *report.segment_names], key="bt_segment"
    )

    table = report.backtest_table(tau, fee)
    chosen = table.loc[segment]
    cols = st.columns(4)
    cols[0].metric("Total return strategi", f"{chosen.loc[STRATEGY, 'Total return (%)']:.0f}%")
    cols[1].metric("Total return buy & hold", f"{chosen.loc[BUY_HOLD, 'Total return (%)']:.0f}%")
    cols[2].metric("Sharpe strategi", f"{chosen.loc[STRATEGY, 'Sharpe']:.2f}")
    cols[3].metric("Max drawdown strategi", f"{chosen.loc[STRATEGY, 'Max drawdown (%)']:.0f}%")

    curves = report.equity_curves(tau, fee, segment).melt(
        "Date", var_name="Strategi", value_name="Ekuitas"
    )
    chart = (
        alt.Chart(curves)
        .mark_line()
        .encode(
            x=alt.X("Date:T", title=None),
            y=alt.Y(
                "Ekuitas:Q",
                scale=alt.Scale(type="log", zero=False),
                title="Ekuitas (awal = 1, log)",
            ),
            color=alt.Color(
                "Strategi:N", scale=alt.Scale(domain=[STRATEGY, BUY_HOLD], range=[BLUE, GRAY])
            ),
            tooltip=["Date:T", "Strategi", alt.Tooltip("Ekuitas:Q", format=".2f")],
        )
        .properties(height=320)
        .interactive()
    )
    st.altair_chart(chart, width="stretch")

    st.markdown("**Metrik per segmen**")
    st.dataframe(table.round(2), width="stretch")
    with st.expander("Sensitivitas ambang (eksploratif)"):
        st.dataframe(report.threshold_sensitivity(fee=fee).round(2), width="stretch")
        st.caption(
            "Hanya untuk melihat kestabilan. Memilih ambang terbaik dari tabel ini berarti "
            "menyesuaikan strategi ke data (overfitting)."
        )
    st.caption(
        "Yang penting bukan total return, melainkan apakah strategi mengalahkan buy and hold "
        "secara konsisten di banyak segmen (bandingkan Sharpe dan max drawdown). Simulasi tidak "
        "memasukkan slippage, pajak, atau batas likuiditas."
    )


# ----------------------------------------------------------------------------- tab tentang
def tab_about(report: BtcReport) -> None:
    st.subheader("Tentang model ini")
    cfg = report.cfg
    st.markdown(
        f"""
**Tujuan.** Memperkirakan *sebaran* harga penutupan Bitcoin 1 sampai {cfg.horizon} hari ke depan,
bukan satu angka tunggal.

**Data.** Harga harian BTC-USD ({report.metadata.get("n_rows", len(report.prices)):,} hari). Fitur
dihitung dari informasi sampai hari ini: log-return, rentang High-Low, badan candle, dan perubahan
volume.

**Model.** LSTM bertumpuk dengan keluaran kuantil (5/25/50/75/95%) untuk tiap horizon, dilatih
dengan *pinball loss*. Model memprediksi log-return kumulatif; harga = `Close(t) x exp(prediksi)`.

**Evaluasi tanpa kebocoran.** Pembagian kronologis, jeda (embargo) {cfg.embargo} hari antar segmen,
scaler hanya dari data train, {cfg.n_folds} fold walk-forward, holdout 10% terakhir, dan beberapa
seed (hasil digabung sebagai ensemble). Hyperparameter dicari dengan Optuna hanya pada fold dev.

**Pembanding.** Kuantil historis konstan (untuk skill) dan "harga tetap" (untuk akurasi median).
"""
    )
    st.markdown("**Konfigurasi**")
    left, right = st.columns(2)
    left.dataframe(
        pd.Series(report.params.as_dict(), name="nilai").astype(str).to_frame(), width="stretch"
    )
    shown = {
        k: str(v)
        for k, v in cfg.as_dict().items()
        if k
        in {
            "horizon",
            "n_folds",
            "dev_frac",
            "val_frac",
            "fee",
            "max_epochs",
            "patience",
            "n_seeds_wf",
            "n_seeds_final",
            "seed",
        }
    }
    right.dataframe(pd.Series(shown, name="nilai").to_frame(), width="stretch")
    st.markdown(
        """
**Keterbatasan**

- Return harian Bitcoin sangat dekat dengan random walk; wajar bila model hanya sedikit lebih baik
  dari baseline. Nilai tambah utamanya ada di estimasi ketidakpastian, bukan di tebakan arah.
- Fold walk-forward terbaru dipakai untuk tuning, sehingga skornya sedikit optimistis. Angka
  paling jujur adalah **Holdout**.
- Rezim pasar berubah-ubah; satu periode holdout hanyalah satu sampel dari rezim tersebut.
- Backtest tanpa slippage, pajak, dan batas likuiditas.
- Untuk pembelajaran, **bukan saran investasi**.
"""
    )


# ------------------------------------------------------------------------------- aplikasi
def render() -> None:
    st.title("Bitcoin LSTM")
    st.caption(
        "Prediksi harga Bitcoin: LSTM kuantil, walk-forward, multi-seed, interval prediksi, "
        "prediksi multi-hari, dan backtest"
    )

    paths = get_paths()
    report = ensure_report(paths)
    sidebar(report, paths)

    eda_tab, forecast_tab, eval_tab, backtest_tab, about_tab, flow_tab = st.tabs(
        [
            "Data & EDA",
            "Prediksi",
            "Evaluasi",
            "Backtest",
            "Tentang",
            "Alur Bitcoin LSTM",
        ]
    )
    with eda_tab:
        tab_eda(report)
    with forecast_tab:
        tab_forecast(report)
    with eval_tab:
        tab_evaluation(report)
    with backtest_tab:
        tab_backtest(report)
    with about_tab:
        tab_about(report)
    with flow_tab:
        render_flow(report)


render()
