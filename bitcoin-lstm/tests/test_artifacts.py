"""Uji simpan dan muat artifact."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pytest

from btclstm.artifacts import load_report, save_report
from btclstm.service import BtcReport


def test_roundtrip_preserves_predictions_and_tables(report: BtcReport, tmp_path: Path) -> None:
    path = save_report(report, tmp_path / "sub" / "r.pkl", {"catatan": "uji"})
    loaded = load_report(path)
    assert loaded.cfg == report.cfg
    assert loaded.params == report.params
    assert loaded.segment_names == report.segment_names
    np.testing.assert_array_equal(loaded.holdout.qs, report.holdout.qs)
    np.testing.assert_allclose(loaded.forecast.q, report.forecast.q)
    assert loaded.forecast.last_date == report.forecast.last_date
    assert loaded.metadata["catatan"] == "uji"
    assert loaded.metadata["created_at"]
    assert loaded.summary_table().equals(report.summary_table())


def test_missing_artifact_has_clear_message(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="btclstm build"):
        load_report(tmp_path / "tidak-ada.pkl")


def test_legacy_format_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "lama.pkl"
    joblib.dump({"model": 1}, path)
    with pytest.raises(ValueError, match="format artifact"):
        load_report(path)
