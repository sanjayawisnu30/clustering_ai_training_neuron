from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from recsys.data import (
    build_interactions,
    build_item_table,
    interaction_matrix,
    merge_sources,
    normalize_name,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("The Elder Scrolls V: Skyrim", "the elder scrolls v skyrim"),
        ("  SPORE™  ", "spore"),
        ("Half-Life   2", "halflife 2"),
        ("Counter-Strike: Global Offensive", "counterstrike global offensive"),
        ("", ""),
    ],
)
def test_normalize_name(raw: str, expected: str) -> None:
    assert normalize_name(raw) == expected


def _plays() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "userid": [1, 1, 2, 2],
            "game_name": ["Alpha", "Beta", "Alpha", "Ghost Game"],
            "hours_played_log": [1.0, 2.0, 3.0, 4.0],
            "game_norm": ["alpha", "beta", "alpha", "ghost game"],
        }
    )


def _catalog() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "appid": [10, 20, 21],
            "name": ["Alpha", "Beta", "Beta"],
            "game_norm": ["alpha", "beta", "beta"],  # "beta" ganda
            "genres": ["RPG", "Action", "Action"],
            "categories": ["Single-player", "Multi-player", "Multi-player"],
            "steamspy_tags": ["Indie", "FPS", "FPS"],
            "price": [1.0, 2.0, 2.0],
        }
    )


def _descriptions() -> pd.DataFrame:
    return pd.DataFrame({"steam_appid": [10, 20, 21], "short_description": ["a", "b", "b2"]})


def test_merge_keeps_unmatched_rows_and_duplicates_by_default() -> None:
    merged = merge_sources(_plays(), _catalog(), _descriptions())
    assert len(merged) == 5  # nama ganda "beta" menambah satu baris
    assert merged["appid"].isna().sum() == 1  # "Ghost Game" tidak ada di katalog


def test_merge_dedupe_catalog_removes_extra_rows() -> None:
    merged = merge_sources(_plays(), _catalog(), _descriptions(), dedupe_catalog=True)
    assert len(merged) == 4


def test_item_table_drops_unmatched_and_builds_features() -> None:
    merged = merge_sources(_plays(), _catalog(), _descriptions(), dedupe_catalog=True)
    items = build_item_table(merged)
    assert items["appid"].dtype.kind == "i"
    assert items["appid"].is_unique
    assert set(items["appid"]) == {10, 20}
    features = items.set_index("appid")["features"]
    assert features[10] == "RPG Single-player Indie"
    assert ";" not in "".join(features)


def test_interactions_use_max_hours_and_index_mapping() -> None:
    plays = pd.DataFrame(
        {
            "userid": [5, 5, 7],
            "appid": [10.0, 10.0, 20.0],
            "hours_played_log": [1.0, 3.0, 2.0],
        }
    )
    items = pd.DataFrame({"appid": [10, 20, 30]})
    inter, user_ids = build_interactions(plays, items)
    assert list(user_ids) == [5, 7]
    row = inter[(inter["userid"] == 5) & (inter["appid"] == 10)].iloc[0]
    assert row["hours_played_log"] == 3.0  # nilai maksimum untuk pasangan yang sama
    matrix = interaction_matrix(inter, len(user_ids), len(items))
    assert matrix.shape == (2, 3)
    assert matrix[0, 0] == 3.0
    assert matrix[1, 1] == 2.0
    assert matrix[:, 2].nnz == 0


def test_interactions_ignore_games_missing_from_items() -> None:
    plays = pd.DataFrame({"userid": [1], "appid": [99.0], "hours_played_log": [1.0]})
    inter, user_ids = build_interactions(plays, pd.DataFrame({"appid": [10]}))
    assert inter.empty
    assert np.size(user_ids) == 0
