"""Uji halaman Bitcoin LSTM di hub tanpa browser memakai ``streamlit.testing.AppTest``.

Data sintetis dipinjam dari uji modul (``bitcoin-lstm/tests/conftest.py``) lewat jalur file, supaya
tidak diduplikasi dan tidak bentrok dengan paket ``tests`` milik hub. Model dilatih sangat kecil
(beberapa detik) sekali per modul.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import joblib
import pytest
from streamlit.testing.v1 import AppTest

from btclstm.artifacts import save_report
from btclstm.config import HyperParams, ModelConfig, Paths
from btclstm.pipeline import build_report

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "app" / "app_pages" / "bitcoin.py"
SYNTHETIC = ROOT / "bitcoin-lstm" / "tests" / "conftest.py"

TINY_CFG = ModelConfig(
    horizon=3,
    n_folds=2,
    n_tune_folds=1,
    max_epochs=2,
    patience=1,
    n_seeds_wf=1,
    n_seeds_final=2,
)
TINY_PARAMS = HyperParams(time_steps=10, n_layers=1, units=8, dropout=0.1, lr=1e-2, batch_size=64)


def _load_synthetic():
    spec = importlib.util.spec_from_file_location("btc_synthetic", SYNTHETIC)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.make_prices()


def run_page(timeout: int = 120) -> AppTest:
    at = AppTest.from_file(str(PAGE), default_timeout=timeout)
    at.run()
    return at


def texts(elements) -> str:
    return " ".join(str(e.value) for e in elements)


def button(at: AppTest, label: str):
    return next(b for b in at.button if b.label == label)


@pytest.fixture(scope="module")
def report():
    return build_report(_load_synthetic(), TINY_PARAMS, TINY_CFG)


@pytest.fixture
def btc_paths(report, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Paths:
    """Folder proyek sementara dengan artifact siap pakai."""
    paths = Paths(root=tmp_path)
    save_report(report, paths.report_file)
    monkeypatch.setenv("BTCLSTM_ROOT", str(tmp_path))
    return paths


def test_page_renders_every_tab_without_error(btc_paths: Paths) -> None:
    at = run_page()
    assert not at.exception
    assert at.title[0].value == "Bitcoin LSTM"
    assert [t.label for t in at.tabs] == [
        "Data & EDA",
        "Prediksi",
        "Evaluasi",
        "Backtest",
        "Tentang",
        "Alur Bitcoin LSTM",
    ]
    assert len(at.get("vega_lite_chart")) >= 10  # EDA, prediksi, evaluasi, backtest, alur


def test_sidebar_shows_model_summary(btc_paths: Paths) -> None:
    at = run_page()
    labels = {m.label for m in at.sidebar.metric}
    assert {"Data sampai", "Harga terakhir", "Horizon", "Seed ensemble"} <= labels


def test_forecast_tab_reacts_to_horizon(btc_paths: Paths) -> None:
    at = run_page()
    first = {m.label: m.value for m in at.metric}
    assert "Median hari ke-3" in first
    at.slider(key="fc_horizon").set_value(1).run()
    assert not at.exception
    assert "Median hari ke-1" in {m.label for m in at.metric}


def test_evaluation_tab_switches_segment(btc_paths: Paths) -> None:
    at = run_page()
    at.selectbox(key="eval_segment").select("WF1").run()
    assert not at.exception
    assert at.selectbox(key="eval_segment").value == "WF1"


def test_backtest_tab_reacts_to_threshold_and_fee(btc_paths: Paths) -> None:
    at = run_page()
    before = {m.label: m.value for m in at.metric}["Total return strategi"]
    at.slider(key="bt_tau").set_value(0.70).run()
    at.slider(key="bt_fee").set_value(1.0).run()
    assert not at.exception
    after = {m.label: m.value for m in at.metric}["Total return strategi"]
    assert before != after


def test_flow_tab_walks_through_every_step(btc_paths: Paths) -> None:
    at = run_page()
    assert not at.exception
    assert "Alur Bitcoin LSTM" in [s.value for s in at.subheader]
    labels = [e.label for e in at.expander]
    for step in (
        "1. Bahan baku",
        "2. Fitur dan target",
        "3. Walk-forward",
        "4. Model: LSTM kuantil",
        "5. Multi-seed",
        "6. Evaluasi",
        "7. Prediksi ke depan",
    ):
        assert any(label.startswith(step) for label in labels), step


def test_missing_artifact_offers_training(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BTCLSTM_ROOT", str(tmp_path))
    at = run_page()
    assert not at.exception
    assert "Artifact belum ada" in texts(at.warning)
    assert len(at.tabs) == 0  # halaman berhenti sebelum menampilkan tab
    assert any(b.label == "Latih model" for b in at.button)


def test_training_without_dataset_reports_missing_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("BTCLSTM_ROOT", str(tmp_path))
    at = run_page()
    button(at, "Latih model").click().run()
    assert "Dataset tidak ditemukan" in texts(at.error)


def test_legacy_artifact_shows_clear_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    paths = Paths(root=tmp_path)
    paths.artifact_dir.mkdir(parents=True)
    joblib.dump({"model": 1}, paths.report_file)
    monkeypatch.setenv("BTCLSTM_ROOT", str(tmp_path))
    at = run_page()
    assert "format artifact" in texts(at.error)
    assert not at.exception
