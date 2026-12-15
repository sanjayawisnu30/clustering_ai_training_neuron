"""Uji CLI end-to-end pada folder proyek sementara berisi data sintetis."""

from __future__ import annotations

import pytest

from btclstm.cli import main
from btclstm.config import HyperParams, ModelConfig, Paths
from btclstm.pipeline import save_best_params


def run(
    argv: list[str], paths: Paths, cfg: ModelConfig, capsys: pytest.CaptureFixture[str]
) -> tuple[int, str, str]:
    code = main(argv, paths=paths, cfg=cfg)
    captured = capsys.readouterr()
    return code, captured.out, captured.err


@pytest.fixture
def built(
    dataset_root: Paths,
    tiny_cfg: ModelConfig,
    tiny_params: HyperParams,
    capsys: pytest.CaptureFixture[str],
) -> Paths:
    """Folder proyek dengan artifact yang sudah dibangun lewat `build`."""
    save_best_params(tiny_params, dataset_root)
    code, out, _ = run(["build"], dataset_root, tiny_cfg, capsys)
    assert code == 0
    assert "Artifact tersimpan" in out
    return dataset_root


def test_eda_prints_quality_and_return_stats(
    dataset_root: Paths, tiny_cfg: ModelConfig, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, _ = run(["eda"], dataset_root, tiny_cfg, capsys)
    assert code == 0
    assert "Jumlah baris" in out
    assert "Kurtosis" in out
    assert "Naik" in out


def test_build_writes_artifact_and_ensemble(built: Paths) -> None:
    assert built.report_file.exists()
    assert (built.ensemble_dir / "config.joblib").exists()
    assert len(list(built.ensemble_dir.glob("seed*.keras"))) == 2


def test_evaluate_forecast_and_backtest_read_the_artifact(
    built: Paths, tiny_cfg: ModelConfig, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, _ = run(["evaluate"], built, tiny_cfg, capsys)
    assert code == 0
    assert "Holdout" in out
    assert "Skill ensemble" in out

    code, out, _ = run(["forecast"], built, tiny_cfg, capsys)
    assert code == 0
    assert "Harga terakhir" in out
    assert "P(naik)" in out

    code, out, _ = run(["backtest", "--tau", "0.55", "--fee", "0.002"], built, tiny_cfg, capsys)
    assert code == 0
    assert "Buy & Hold" in out
    assert "0.55" in out


def test_commands_that_need_an_artifact_fail_cleanly(
    dataset_root: Paths, tiny_cfg: ModelConfig, capsys: pytest.CaptureFixture[str]
) -> None:
    code, _, err = run(["forecast"], dataset_root, tiny_cfg, capsys)
    assert code == 1
    assert "btclstm build" in err


def test_missing_dataset_is_a_clean_error(
    tmp_path, tiny_cfg: ModelConfig, capsys: pytest.CaptureFixture[str]
) -> None:
    code, _, err = run(["eda"], Paths(root=tmp_path), tiny_cfg, capsys)
    assert code == 1
    assert "dataset tidak ditemukan" in err


def test_quick_config_shrinks_the_run(tiny_cfg: ModelConfig) -> None:
    quick = tiny_cfg.quick()
    assert quick.max_epochs <= 4
    assert quick.n_seeds_final == 2
    assert quick.n_trials == 3
    assert quick.is_quick is True
    assert tiny_cfg.is_quick is False


def test_tune_saves_best_params(
    dataset_root: Paths, tiny_cfg: ModelConfig, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, _ = run(["tune", "--trials", "1"], dataset_root, tiny_cfg, capsys)
    assert code == 0
    assert "Parameter terbaik" in out
    assert dataset_root.best_params_file.exists()
    assert dataset_root.trials_csv.exists()
