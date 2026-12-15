"""Uji ``BtcReport``: tabel evaluasi, prediksi, dan backtest dari hasil pelatihan kecil."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from btclstm.service import ALL_OOS, BUY_HOLD, STRATEGY, BtcReport


def test_report_has_every_segment_and_a_holdout(report: BtcReport) -> None:
    assert report.segment_names == ["WF1", "WF2", "Holdout"]
    assert report.holdout.name == "Holdout"
    assert report.holdout.n_seeds == 2  # n_seeds_final pada konfigurasi uji
    assert report.segment("WF1").n_seeds == 1
    with pytest.raises(KeyError, match="tidak ada"):
        report.segment("WF9")


def test_quantiles_are_sorted_and_shapes_consistent(report: BtcReport) -> None:
    for seg in report.segments:
        n = len(seg.dates)
        assert seg.qs.shape == (seg.n_seeds, n, report.cfg.horizon, report.cfg.n_quantiles)
        assert seg.y.shape == (n, report.cfg.horizon)
        assert np.all(np.diff(seg.q_ens, axis=-1) >= 0)


def test_summary_table_has_one_row_per_segment(report: BtcReport) -> None:
    table = report.summary_table()
    assert list(table.index) == report.segment_names
    for column in ("Skill ensemble", "Cov90", "Cov50", "MAE/naif h=1", "Arah benar h=1"):
        assert column in table.columns
    assert table["Cov90"].between(0, 1).all()
    assert table["Skill per seed (std)"].ge(0).all()


def test_horizon_table_covers_all_horizons(report: BtcReport) -> None:
    table = report.horizon_table("Holdout")
    assert list(table.index) == [1, 2, 3]
    assert (table["pinball"] > 0).all()
    assert (table["width90_%"] >= 0).all()


def test_fan_and_path_frames(report: BtcReport) -> None:
    fan = report.fan_1d("Holdout")
    assert {"Date", "Aktual", "P05", "P50", "P95"} <= set(fan.columns)
    assert (fan["P05"] <= fan["P95"]).all()
    path = report.path_forecast("Holdout", 0)
    assert list(path["Hari"]) == [0, 1, 2, 3]
    assert path.loc[0, "Aktual"] == path.loc[0, "P50"]  # semua bermula dari harga asal
    with pytest.raises(IndexError):
        report.path_forecast("Holdout", 10_000)


def test_forecast_frame_dates_and_monotone_quantiles(report: BtcReport) -> None:
    frame = report.forecast_frame()
    assert len(frame) == report.cfg.horizon
    assert pd.Timestamp(frame.index[0]) == report.forecast.last_date + pd.Timedelta(days=1)
    cols = ["P05", "P25", "P50", "P75", "P95"]
    assert (frame[cols].diff(axis=1).iloc[:, 1:] >= 0).all().all()
    assert frame["P(naik)"].between(0, 1).all()


def test_oos_series_is_contiguous_in_time(report: BtcReport) -> None:
    oos = report.oos_frame()
    assert oos["Date"].is_monotonic_increasing
    assert (oos["Date"].diff().dropna() == pd.Timedelta(days=1)).all()
    assert oos["p_up"].between(0, 1).all()


def test_backtest_table_and_curves(report: BtcReport) -> None:
    table = report.backtest_table()
    assert set(table.index.get_level_values("Segmen")) == {ALL_OOS, *report.segment_names}
    assert set(table.index.get_level_values("Strategi")) == {STRATEGY, BUY_HOLD}
    assert (table.xs(BUY_HOLD, level="Strategi")["Jumlah transaksi"] == 1).all()
    curves = report.equity_curves(segment="Holdout")
    assert list(curves.columns) == ["Date", STRATEGY, BUY_HOLD]
    assert len(curves) == len(report.holdout.dates)


def test_threshold_above_one_means_never_in_market(report: BtcReport) -> None:
    table = report.threshold_sensitivity(taus=(1.1,))
    assert table.iloc[0]["Di pasar (%)"] == 0
    assert table.iloc[0]["Total return (%)"] == pytest.approx(0.0)


def test_higher_fee_never_improves_the_strategy(report: BtcReport) -> None:
    cheap = report.backtest_table(fee=0.0).loc[(ALL_OOS, STRATEGY), "Total return (%)"]
    costly = report.backtest_table(fee=0.01).loc[(ALL_OOS, STRATEGY), "Total return (%)"]
    assert costly <= cheap
