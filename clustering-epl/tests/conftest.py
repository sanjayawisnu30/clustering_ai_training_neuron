"""Fixture bersama: dunia mini pemain sintetis dengan tiga arketipe yang jelas.

Skema kolom meniru CSV asli sehingga ``clean_players`` bisa diuji end-to-end tanpa dataset asli.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from eplcluster.config import ModelConfig, Paths

# rata-rata statistik PER PENAMPILAN tiap arketipe
ARCHETYPES: dict[str, dict[str, float]] = {
    "Defender": {
        "Goals": 0.02, "Assists": 0.03, "Tackles": 2.5, "Interceptions": 2.0, "Clearances": 6.0,
        "Passes": 35.0, "Crosses": 0.3, "Offsides": 0.02, "Fouls": 1.1, "Through balls": 0.01,
    },
    "Midfielder": {
        "Goals": 0.06, "Assists": 0.20, "Tackles": 1.2, "Interceptions": 0.7, "Clearances": 0.5,
        "Passes": 55.0, "Crosses": 2.5, "Offsides": 0.08, "Fouls": 0.9, "Through balls": 0.30,
    },
    "Forward": {
        "Goals": 0.45, "Assists": 0.15, "Tackles": 0.5, "Interceptions": 0.3, "Clearances": 0.2,
        "Passes": 18.0, "Crosses": 0.6, "Offsides": 0.7, "Fouls": 0.6, "Through balls": 0.08,
    },
}  # fmt: skip

PER_TYPE = 40


def make_raw_players(seed: int = 7) -> pd.DataFrame:
    """Data mentah sintetis: 3 posisi x 40 pemain, 6 kiper, beberapa laga sedikit, data kosong."""
    rng = np.random.default_rng(seed)
    rows = []
    for position, means in ARCHETYPES.items():
        for i in range(PER_TYPE):
            apps = int(rng.integers(30, 300))
            row = {
                "Name": f"{position[:3]} Player {i:02d}",
                "Position": position,
                "Age": int(rng.integers(19, 36)),
                "Appearances": apps,
            }
            for stat, mean in means.items():
                row[stat] = round(max(0.0, rng.normal(mean, mean * 0.10 + 0.01)) * apps)
            rows.append(row)
    df = pd.DataFrame(rows)

    # kolom lain yang ada di CSV asli
    df["Headed goals"] = (df["Goals"] * 0.2).round()
    df["Goals with right foot"] = (df["Goals"] * 0.5).round()
    df["Goals with left foot"] = (df["Goals"] * 0.3).round()
    df["Last man tackles"] = np.where(
        df["Position"] == "Defender", (df["Appearances"] * 0.05).round(), np.nan
    )
    df["Headed Clearance"] = (df["Clearances"] * 0.5).round()
    df["Big chances created"] = (df["Assists"] * 0.8).round()
    df["Yellow cards"] = (df["Fouls"] * 0.1).round()
    df["Red cards"] = 0
    df["Passes per match"] = (df["Passes"] / df["Appearances"]).round(2)
    # kolom tembakan: tidak dicatat untuk bek
    shots = (df["Goals"] * 5).round()
    df["Shots"] = np.where(df["Position"] == "Defender", np.nan, shots)
    df["Shots on target"] = df["Shots"] * 0.4
    df["Shooting accuracy %"] = np.where(df["Shots"].isna(), np.nan, 40.0)
    df["Shooting accuracy %"] = df["Shooting accuracy %"].map(
        lambda v: f"{v:.0f}%" if v == v else v
    )
    df["Goals per match"] = (df["Goals"] / df["Appearances"]).round(2)
    # statistik lanjutan: kosong untuk sebagian pemain
    block_missing = df.index % 5 == 0
    for stat, base in {
        "Duels won": 3.0, "Duels lost": 3.0, "Aerial battles won": 1.0,
        "Aerial battles lost": 1.0, "Accurate long balls": 1.5,
    }.items():  # fmt: skip
        df[stat] = np.where(block_missing, np.nan, (base * df["Appearances"]).round())
    df["Tackle success %"] = pd.Series("65%", index=df.index).mask(block_missing)
    df["Cross accuracy %"] = pd.Series("20%", index=df.index).mask(block_missing)
    # kolom yang harus dibuang
    for col in ("Club", "Nationality"):
        df[col] = "X"
    df["Wins"] = 10
    df["Saves"] = np.nan

    keepers = pd.DataFrame(
        {
            "Name": [f"Keeper {i}" for i in range(6)],
            "Position": "Goalkeeper",
            "Age": 28,
            "Appearances": 30,
            "Saves": 80.0,
        }
    )
    df = pd.concat([df, keepers], ignore_index=True)
    # beberapa pemain dengan sedikit laga (disaring) dan satu tanpa usia (dibuang)
    df.loc[1, "Appearances"] = 2
    df.loc[2, "Appearances"] = 4
    df.loc[3, "Age"] = np.nan
    return df.sample(frac=1.0, random_state=1).reset_index(drop=True)


@pytest.fixture(scope="session")
def raw_players() -> pd.DataFrame:
    return make_raw_players()


@pytest.fixture(scope="session")
def small_cfg() -> ModelConfig:
    """Konfigurasi kecil/cepat; data sintetis punya 3 kelompok."""
    return ModelConfig(k_min=2, k_max=4, k_eval_max=5, n_seeds=3, n_init=3, min_cluster_players=20)


@pytest.fixture
def dataset_root(tmp_path: Path, raw_players: pd.DataFrame) -> Paths:
    """Folder proyek sementara berisi CSV sintetis, untuk menguji CLI/pipeline."""
    paths = Paths(root=tmp_path)
    paths.dataset_dir.mkdir(parents=True)
    raw_players.to_csv(paths.players_csv, index=False)
    return paths
