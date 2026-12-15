"""Uji simpan/muat artifact."""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
import pytest

from eplcluster.artifacts import ARTIFACT_VERSION, load_model, save_model
from eplcluster.config import ModelConfig
from eplcluster.data import clean_players
from eplcluster.pipeline import fit_model


@pytest.fixture(scope="module")
def model(raw_players: pd.DataFrame, small_cfg: ModelConfig):
    return fit_model(clean_players(raw_players), small_cfg)


def test_round_trip_preserves_everything(model, tmp_path) -> None:
    path = save_model(model, tmp_path / "sub" / "model.pkl", metadata={"catatan": "uji"})
    loaded = load_model(path)
    assert loaded.k == model.k
    assert loaded.cfg == model.cfg
    assert np.allclose(loaded.z, model.z)
    assert np.allclose(loaded.proba, model.proba)
    pd.testing.assert_frame_equal(loaded.players, model.players)
    assert loaded.metadata["catatan"] == "uji"
    assert loaded.metadata["created_at"]
    # pipeline hasil muat harus menghasilkan koordinat yang sama
    assert np.allclose(loaded.pipeline[:-1].transform(loaded.features), model.z)


def test_loaded_model_answers_questions(model, tmp_path) -> None:
    loaded = load_model(save_model(model, tmp_path / "m.pkl"))
    name = model.players["Name"].iloc[0]
    pd.testing.assert_frame_equal(loaded.similar_players(name, 5), model.similar_players(name, 5))


def test_missing_artifact_gives_clear_message(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="eplcluster build"):
        load_model(tmp_path / "tidak-ada.pkl")


def test_wrong_format_is_rejected(tmp_path) -> None:
    path = tmp_path / "lama.pkl"
    joblib.dump({"model": 1}, path)
    with pytest.raises(ValueError, match="format artifact"):
        load_model(path)
    joblib.dump({"version": ARTIFACT_VERSION + 1}, path)
    with pytest.raises(ValueError, match="format artifact"):
        load_model(path)
