from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from recsys.artifacts import load_recommender, save_recommender
from recsys.service import Recommender

from .conftest import DENSE, USER_IDS


def test_recommend_excludes_played_and_is_sorted(recommender: Recommender) -> None:
    frame = recommender.recommend(100, top_n=5)  # user 100 memainkan Alpha Quest dan Beta Strike
    assert not {"Alpha Quest", "Beta Strike"} & set(frame["name"])
    assert frame["skor"].is_monotonic_decreasing
    assert (frame["skor"] > 0).all()
    assert {"name", "genres", "price", "skor", "dorongan_utama"} <= set(frame.columns)


def test_recommend_is_personalised(recommender: Recommender) -> None:
    # user 100 punya tetangga yang memainkan Gamma Racer (item 2)
    assert "Gamma Racer" in set(recommender.recommend(100, top_n=5)["name"])


def test_recommend_unknown_user_raises(recommender: Recommender) -> None:
    with pytest.raises(KeyError, match="recommend_from_games"):
        recommender.recommend(999)


def test_recommend_every_known_user_never_returns_played_games(recommender: Recommender) -> None:
    for row, uid in enumerate(USER_IDS):
        played = set(recommender.items["name"].iloc[np.flatnonzero(DENSE[row])])
        assert not played & set(recommender.recommend(int(uid), top_n=6)["name"])


def test_from_games_ignores_unknown_names(
    recommender: Recommender, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING, logger="recsys"):
        frame = recommender.recommend_from_games(["alpha quest!", "Game Ngawur"], top_n=4)
    assert frame.attrs["unknown"] == ["Game Ngawur"]
    assert "Alpha Quest" not in set(frame["name"])  # game favorit tidak direkomendasikan lagi
    assert "Game Ngawur" in caplog.text


def test_from_games_without_history_falls_back_to_popularity(recommender: Recommender) -> None:
    frame = recommender.recommend_from_games([], top_n=3)
    assert frame["name"].tolist()[0] == "Alpha Quest"  # game paling populer (4 pemain)
    assert set(frame["dorongan_utama"]) == {"Popularitas"}
    assert frame.attrs["unknown"] == []


def test_played_games_ordered_by_hours(recommender: Recommender) -> None:
    assert recommender.played_games(102, top_n=2) == ["Beta Strike", "Alpha Quest"]


def test_constructor_validates_shapes(recommender: Recommender) -> None:
    with pytest.raises(ValueError, match="user_ids"):
        Recommender(
            recommender.interactions,
            USER_IDS[:-1],
            recommender.items,
            recommender.content_sim,
            weights=(1, 1, 1, 2),
            neighbors=3,
        )
    with pytest.raises(ValueError, match="bobot"):
        Recommender(
            recommender.interactions,
            USER_IDS,
            recommender.items,
            recommender.content_sim,
            weights=(1, 2),
            neighbors=3,
        )


def test_artifact_roundtrip_keeps_recommendations(recommender: Recommender, tmp_path: Path) -> None:
    path = save_recommender(recommender, tmp_path / "nested" / "model.pkl", {"note": "uji"})
    restored = load_recommender(path)
    before, after = recommender.recommend(100, 5), restored.recommend(100, 5)
    assert before["name"].tolist() == after["name"].tolist()
    assert np.allclose(before["skor"], after["skor"], atol=1e-4)
    assert restored.weights == recommender.weights
    assert restored.neighbors == recommender.neighbors


def test_load_missing_or_wrong_format_gives_clear_errors(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="recsys build"):
        load_recommender(tmp_path / "tidak-ada.pkl")
    import joblib

    legacy = tmp_path / "legacy.pkl"
    joblib.dump({"R_full": 1}, legacy)  # format lama dari notebook
    with pytest.raises(ValueError, match="format artifact"):
        load_recommender(legacy)


def test_component_scores_are_normalised(recommender: Recommender) -> None:
    played = recommender.interactions[[0]].toarray()
    comps = recommender.component_scores(played, np.array([0]))
    for scores in comps.values():
        assert scores.min() >= 0
        assert scores.max() <= 1.0 + 1e-12
        assert not scores[0, played[0] > 0].any()  # game yang dimainkan selalu 0


def test_items_without_description_columns_still_work(recommender: Recommender) -> None:
    minimal = recommender.items[["name"]].copy()
    rec = Recommender(
        recommender.interactions,
        USER_IDS,
        minimal,
        recommender.content_sim,
        weights=(1, 1, 1, 2),
        neighbors=3,
    )
    assert isinstance(rec.recommend(100, 3), pd.DataFrame)


def test_has_user_and_played_games_unknown_user(recommender: Recommender) -> None:
    assert recommender.has_user(100)
    assert not recommender.has_user(999)
    with pytest.raises(KeyError, match="999"):
        recommender.played_games(999)


def test_history_size_counts_distinct_games(recommender: Recommender) -> None:
    assert recommender.history_size(101) == 3
    assert (recommender.n_users, recommender.n_items) == (7, 6)
    with pytest.raises(KeyError):
        recommender.history_size(999)


def test_artifact_keeps_metadata_and_created_at(recommender: Recommender, tmp_path: Path) -> None:
    path = save_recommender(recommender, tmp_path / "m.pkl", {"note": "uji"})
    restored = load_recommender(path)
    assert restored.metadata["note"] == "uji"
    assert restored.metadata["created_at"]


# ------------------------------------------------------------ explain / per komponen
def test_explain_contributions_sum_to_score_and_exclude_played(recommender: Recommender) -> None:
    exp = recommender.explain(100, top_n=4)
    assert np.allclose(exp.contribution.sum(axis=1), exp.score)
    assert exp.score.is_monotonic_decreasing
    assert not {"Alpha Quest", "Beta Strike"} & set(exp.games["name"])  # sudah dimainkan user 100
    assert sum(exp.weights) == pytest.approx(1.0)
    assert exp.normalized.to_numpy().min() >= 0
    assert exp.normalized.to_numpy().max() <= 1.0 + 1e-12


def test_explain_matches_recommend_with_default_weights(recommender: Recommender) -> None:
    exp = recommender.explain(101, top_n=3)
    assert exp.games["name"].tolist() == recommender.recommend(101, top_n=3)["name"].tolist()


def test_explain_custom_weights_change_ranking(recommender: Recommender) -> None:
    only_popularity = recommender.explain(100, top_n=3, weights=(1, 0, 0, 0))
    names = recommender.items["name"].tolist()
    unplayed = [n for n in names if n not in {"Alpha Quest", "Beta Strike"}]
    expected = max(unplayed, key=lambda n: recommender.popularity[names.index(n)])
    assert only_popularity.games["name"].iloc[0] == expected
    with pytest.raises(ValueError, match="positif"):
        recommender.explain(100, weights=(0, 0, 0, 0))


def test_explain_raw_popularity_equals_player_counts(recommender: Recommender) -> None:
    exp = recommender.explain(100, top_n=3)
    names = recommender.items["name"].tolist()
    for name, raw_pop in zip(exp.games["name"], exp.raw["Popularitas"], strict=True):
        assert raw_pop == recommender.popularity[names.index(name)]


def test_explain_unknown_user_raises(recommender: Recommender) -> None:
    with pytest.raises(KeyError, match="999"):
        recommender.explain(999)


def test_recommend_by_component_lists(recommender: Recommender) -> None:
    lists = recommender.recommend_by_component(100, top_n=3)
    assert list(lists) == ["Popularitas", "Content-based", "User-based CF", "Item-based CF"]
    for names in lists.values():
        assert len(names) <= 3
        assert not {"Alpha Quest", "Beta Strike"} & set(names)
    # game paling populer yang belum dimainkan user 100 adalah Gamma Racer (3 pemain)
    assert lists["Popularitas"][0] == "Gamma Racer"
