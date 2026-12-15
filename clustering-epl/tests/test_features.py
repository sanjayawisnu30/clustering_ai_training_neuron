"""Uji rekayasa fitur dan seleksi fitur redundan."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from eplcluster.data import clean_players
from eplcluster.features import (
    PER_MATCH_SUFFIX,
    assert_no_leakage,
    build_features,
    prune_correlated,
)


@pytest.fixture(scope="module")
def players(raw_players: pd.DataFrame) -> pd.DataFrame:
    return clean_players(raw_players)


def test_min_appearances_filter(players: pd.DataFrame) -> None:
    df_model, x_all = build_features(players, min_appearances=5)
    assert (df_model["Appearances"] >= 5).all()
    assert len(df_model) < len(players)
    assert len(x_all) == len(df_model)


def test_counts_are_divided_by_appearances(players: pd.DataFrame) -> None:
    df_model, x_all = build_features(players, min_appearances=5)
    expected = df_model["Tackles"] / df_model["Appearances"]
    assert x_all[f"Tackles{PER_MATCH_SUFFIX}"].to_numpy() == pytest.approx(expected.to_numpy())


def test_rate_columns_are_untouched_and_career_columns_excluded(players: pd.DataFrame) -> None:
    df_model, x_all = build_features(players, min_appearances=5)
    assert x_all["Tackle success %"].equals(df_model["Tackle success %"])
    assert not any(c.startswith(("Age", "Appearances", "Passes per match")) for c in x_all.columns)


def test_position_and_name_never_become_features(players: pd.DataFrame) -> None:
    _, x_all = build_features(players, min_appearances=5)
    assert not {"Position", "Name"} & set(x_all.columns)
    with pytest.raises(ValueError, match="identitas"):
        assert_no_leakage(x_all.assign(Position=1))


def test_use_advanced_stats_false_drops_those_features(players: pd.DataFrame) -> None:
    _, with_adv = build_features(players, 5)
    _, without = build_features(players, 5, use_advanced_stats=False)
    assert without.shape[1] < with_adv.shape[1]
    assert "Duels won /laga" not in without.columns
    assert "Tackle success %" not in without.columns


def _redundant_frame(n: int = 200) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    a = rng.normal(size=n)
    return pd.DataFrame(
        {
            "a": a,
            "a_copy": a * 2 + rng.normal(scale=0.01, size=n),  # hampir identik dengan a
            "b": rng.normal(size=n),
            "c": rng.normal(size=n),
        }
    )


def test_prune_correlated_drops_one_of_a_redundant_pair() -> None:
    kept, log = prune_correlated(_redundant_frame(), threshold=0.9)
    assert kept.shape[1] == 3
    assert not {"a", "a_copy"} <= set(kept.columns)  # salah satunya dibuang
    assert len(log) == 1
    assert log.iloc[0]["korelasi"] > 0.9


def test_prune_correlated_keeps_everything_when_below_threshold() -> None:
    frame = _redundant_frame().drop(columns="a_copy")
    kept, log = prune_correlated(frame, threshold=0.9)
    assert list(kept.columns) == list(frame.columns)
    assert log.empty
    assert list(log.columns) == ["fitur_1", "fitur_2", "korelasi", "dibuang"]


def test_prune_correlated_works_with_read_only_pandas_arrays() -> None:
    """Regresi: np.fill_diagonal pada .values gagal (read-only) di pandas >= 3 (copy-on-write)."""
    kept, _ = prune_correlated(_redundant_frame(), threshold=0.9)
    assert kept.shape[1] == 3


def test_prune_does_not_mutate_input() -> None:
    frame = _redundant_frame()
    before = frame.copy()
    prune_correlated(frame, 0.9)
    pd.testing.assert_frame_equal(frame, before)
