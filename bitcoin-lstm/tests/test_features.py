"""Uji fitur dan target."""

from __future__ import annotations

import numpy as np
import pytest

from btclstm.config import FEATURES
from btclstm.features import build_features, make_targets


def test_targets_are_cumulative_log_returns() -> None:
    close = np.array([100.0, 110.0, 99.0, 120.0, 130.0])
    y = make_targets(close, 2)
    assert y.shape == (5, 2)
    assert y[0, 0] == pytest.approx(np.log(110 / 100))
    assert y[0, 1] == pytest.approx(np.log(99 / 100))
    assert y[2, 1] == pytest.approx(np.log(130 / 99))
    assert np.isnan(y[3, 1])
    assert np.isnan(y[4]).all()  # ekor belum lengkap


def test_targets_reject_bad_horizon() -> None:
    with pytest.raises(ValueError):
        make_targets(np.array([1.0, 2.0]), 0)


def test_features_use_only_past_and_present(prices) -> None:
    feat = build_features(prices)
    assert list(feat.columns) == list(FEATURES)
    assert feat.iloc[0].isna().any()  # baris pertama: diff
    assert not feat.iloc[1:].isna().any().any()
    # mengubah harga masa depan tidak boleh mengubah fitur hari-hari sebelumnya
    changed = prices.copy()
    changed.loc[300:, "Close"] *= 5
    assert feat.iloc[:300].equals(build_features(changed).iloc[:300])
