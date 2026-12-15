"""Uji pembagian data: urutan, embargo, anti-kebocoran, scaler hanya dari train."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from btclstm.config import FEATURES, ModelConfig
from btclstm.dataset import SeriesData


@pytest.fixture(scope="module")
def series(prices, tiny_cfg) -> SeriesData:
    return SeriesData(prices, tiny_cfg)


def test_segments_are_contiguous_and_end_at_last_valid(series: SeriesData) -> None:
    segments = series.segments()
    assert [s.name for s in segments] == ["WF1", "WF2", "Holdout"]
    for prev, nxt in itertools.pairwise(segments):
        assert nxt.start == prev.end + 1
    assert segments[-1].end == series.last_valid
    assert not np.isnan(series.targets[series.last_valid]).any()


def test_fold_respects_chronology_and_embargo(series: SeriesData, tiny_cfg: ModelConfig) -> None:
    seg = series.segments()[0]
    fold = series.make_fold(seg.start, seg.end, 10)
    gap = tiny_cfg.embargo
    assert fold.tr.max() + gap < fold.va.min()  # train -> val
    assert fold.va.max() + gap < fold.te.min()  # val -> test
    assert np.all(np.diff(fold.tr) == 1)
    # target train (sampai t+horizon) tidak boleh menyentuh periode validation
    assert fold.tr.max() + tiny_cfg.horizon < fold.va.min()


def test_scaler_is_fit_on_train_rows_only(series: SeriesData) -> None:
    seg = series.segments()[1]
    fold = series.make_fold(seg.start, seg.end, 10)
    train_rows = series.f_raw[1 : fold.tr[-1] + 1]
    np.testing.assert_allclose(fold.scaler_x.mean_, train_rows.mean(axis=0))
    np.testing.assert_allclose(fold.scaler_y.mean_, series.targets[fold.tr].mean(axis=0))


def test_windows_have_expected_shape_and_content(series: SeriesData) -> None:
    seg = series.segments()[0]
    fold = series.make_fold(seg.start, seg.end, 10)
    assert fold.x_tr.shape == (len(fold.tr), 10, len(FEATURES))
    assert fold.y_tr.shape == (len(fold.tr), 3)
    i = fold.te[0]
    np.testing.assert_allclose(fold.x_te[0], fold.xs[i - 9 : i + 1])
    assert fold.close_te[0] == series.close[i]


def test_final_fold_has_no_test_and_uses_all_data(series: SeriesData) -> None:
    fold = series.make_final_fold(10)
    assert len(fold.te) == 0
    assert fold.x_te is None
    assert fold.va.max() == series.last_valid
    assert series.last_window(fold).shape == (1, 10, len(FEATURES))


def test_too_short_history_is_rejected(prices, tiny_cfg) -> None:
    with pytest.raises(ValueError, match="terlalu pendek"):
        SeriesData(prices.head(200), tiny_cfg).segments()


def test_time_steps_larger_than_history_is_rejected(series: SeriesData) -> None:
    seg = series.segments()[0]
    with pytest.raises(ValueError, match="terlalu sedikit"):
        series.make_fold(seg.start, seg.end, 400)
