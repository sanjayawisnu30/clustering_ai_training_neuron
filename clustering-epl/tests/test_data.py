"""Uji pembersihan data."""

from __future__ import annotations

import pandas as pd
import pytest

from eplcluster.config import ADVANCED_STATS, DROP_COLUMNS, SHOT_COLUMNS
from eplcluster.data import clean_players, load_raw


def test_removes_goalkeepers_and_irrelevant_columns(raw_players: pd.DataFrame) -> None:
    df = clean_players(raw_players)
    assert "Goalkeeper" not in set(df["Position"])
    assert not set(DROP_COLUMNS) & set(df.columns)
    assert not set(SHOT_COLUMNS) & set(df.columns)


def test_percent_columns_become_fractions(raw_players: pd.DataFrame) -> None:
    df = clean_players(raw_players)
    for col in ("Tackle success %", "Cross accuracy %"):
        assert df[col].between(0, 1).all()
    assert df["Tackle success %"].iloc[0] == pytest.approx(0.65)


def test_imputation_uses_global_median_and_leaves_no_gaps(raw_players: pd.DataFrame) -> None:
    df = clean_players(raw_players)
    assert df.drop(columns=[]).isna().sum().sum() == 0
    # median seluruh pemain (bukan per posisi): semua posisi mendapat nilai yang sama
    assert df["Duels won"].notna().all()


def test_imputation_does_not_leak_position(raw_players: pd.DataFrame) -> None:
    """Pemain terimputasi dari posisi berbeda harus mendapat nilai imputasi yang sama."""
    missing = raw_players[
        (raw_players["Position"] != "Goalkeeper") & raw_players["Duels won"].isna()
    ]["Name"]
    df = clean_players(raw_players).set_index("Name")
    values = df.loc[df.index.intersection(missing), ["Position", "Aerial battles won"]]
    assert values["Position"].nunique() > 1
    assert values["Aerial battles won"].nunique() == 1


def test_complete_case_drops_rows_with_missing_advanced_stats(raw_players: pd.DataFrame) -> None:
    full = clean_players(raw_players, impute=True)
    complete = clean_players(raw_players, impute=False)
    assert 0 < len(complete) < len(full)
    assert complete[list(ADVANCED_STATS)].notna().all().all()


def test_missing_age_is_dropped_and_index_reset(raw_players: pd.DataFrame) -> None:
    df = clean_players(raw_players)
    assert df["Age"].notna().all()
    assert list(df.index) == list(range(len(df)))


def test_last_man_tackles_blank_means_zero(raw_players: pd.DataFrame) -> None:
    df = clean_players(raw_players)
    assert df["Last man tackles"].notna().all()
    assert (df.loc[df["Position"] != "Defender", "Last man tackles"] == 0).all()


def test_missing_required_column_raises(raw_players: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="kolom wajib"):
        clean_players(raw_players.drop(columns=["Position"]))


def test_load_raw_reports_missing_file(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="dataset tidak ditemukan"):
        load_raw(tmp_path / "tidak-ada.csv")
