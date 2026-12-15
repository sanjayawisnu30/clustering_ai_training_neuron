"""Uji CLI end-to-end pada folder proyek sementara berisi data sintetis."""

from __future__ import annotations

import pytest

from eplcluster.cli import main
from eplcluster.config import Paths


def run(argv: list[str], paths: Paths, capsys: pytest.CaptureFixture[str]) -> tuple[int, str, str]:
    code = main(argv, paths=paths)
    captured = capsys.readouterr()
    return code, captured.out, captured.err


@pytest.fixture
def built(dataset_root: Paths, capsys: pytest.CaptureFixture[str]) -> Paths:
    """Folder proyek dengan artifact yang sudah dibangun lewat `build`."""
    code, out, _ = run(["build"], dataset_root, capsys)
    assert code == 0
    assert "Artifact tersimpan" in out
    return dataset_root


def test_build_writes_artifact_and_tables(built: Paths) -> None:
    assert built.artifact_file.exists()
    assert built.clusters_csv.exists()
    assert built.summary_csv.exists()


def test_profile_prints_every_cluster(built: Paths, capsys: pytest.CaptureFixture[str]) -> None:
    code, out, _ = run(["profile", "--raw"], built, capsys)
    assert code == 0
    assert "posisi dominan" in out
    assert "Median per penampilan" in out


def test_similar_for_a_known_player(built: Paths, capsys: pytest.CaptureFixture[str]) -> None:
    code, out, _ = run(["similar", "--player", "def player 05", "--top", "3"], built, capsys)
    assert code == 0
    assert "Def Player 05 berada di cluster" in out
    assert "kemiripan" in out


def test_similar_for_unknown_player_is_a_clean_error(
    built: Paths, capsys: pytest.CaptureFixture[str]
) -> None:
    code, _, err = run(["similar", "--player", "Zzzz Qqqq"], built, capsys)
    assert code == 1
    assert "Error: pemain 'Zzzz Qqqq' tidak ada di data" in err


def test_hybrid_command(built: Paths, capsys: pytest.CaptureFixture[str]) -> None:
    code, out, _ = run(["hybrid", "--threshold", "1.01", "--top", "3"], built, capsys)
    assert code == 0
    assert "peluang_1" in out
    code, out, _ = run(["hybrid", "--threshold", "0.0"], built, capsys)
    assert "Tidak ada pemain" in out


def test_commands_need_the_artifact(
    dataset_root: Paths, capsys: pytest.CaptureFixture[str]
) -> None:
    code, _, err = run(["profile"], dataset_root, capsys)
    assert code == 1
    assert "eplcluster build" in err


def test_missing_dataset_is_a_clean_error(tmp_path, capsys: pytest.CaptureFixture[str]) -> None:
    code, _, err = run(["build"], Paths(root=tmp_path), capsys)
    assert code == 1
    assert "dataset tidak ditemukan" in err


def test_evaluate_reports_k_table(dataset_root: Paths, capsys: pytest.CaptureFixture[str]) -> None:
    code, out, _ = run(["evaluate"], dataset_root, capsys)
    assert code == 0
    for text in ("Metrik per k", "Peringkat kandidat k", "k terpilih"):
        assert text in out


def test_no_advanced_stats_flag_changes_the_feature_set(
    dataset_root: Paths, capsys: pytest.CaptureFixture[str]
) -> None:
    _, with_adv, _ = run(["evaluate"], dataset_root, capsys)
    code, without, _ = run(["--no-advanced-stats", "evaluate"], dataset_root, capsys)
    assert code == 0
    n_features = lambda text: int(text.split("fitur: ")[1].split(" ")[0])  # noqa: E731
    assert n_features(without) < n_features(with_adv)
