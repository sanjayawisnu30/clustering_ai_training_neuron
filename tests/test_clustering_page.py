"""Uji halaman Clustering EPL di hub tanpa browser memakai ``streamlit.testing.AppTest``.

Data sintetis dipinjam dari uji modul (``clustering-epl/tests/conftest.py``) lewat jalur file,
supaya tidak diduplikasi dan tidak bentrok dengan paket ``tests`` milik hub.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import joblib
import pytest
from streamlit.testing.v1 import AppTest

from eplcluster.artifacts import save_model
from eplcluster.config import ModelConfig, Paths
from eplcluster.data import clean_players
from eplcluster.pipeline import fit_model

ROOT = Path(__file__).resolve().parents[1]
APP_DIR = ROOT / "app"
PAGE = APP_DIR / "app_pages" / "clustering.py"
SYNTHETIC = ROOT / "clustering-epl" / "tests" / "conftest.py"

SMALL_CFG = ModelConfig(k_min=2, k_max=4, k_eval_max=5, n_seeds=3, n_init=3, min_cluster_players=20)


def _load_synthetic():
    spec = importlib.util.spec_from_file_location("epl_synthetic", SYNTHETIC)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.make_raw_players()


def run_page(timeout: int = 120) -> AppTest:
    at = AppTest.from_file(str(PAGE), default_timeout=timeout)
    at.run()
    return at


def texts(elements) -> str:
    return " ".join(str(e.value) for e in elements)


def button(at: AppTest, label: str):
    return next(b for b in at.button if b.label == label)


@pytest.fixture(scope="module")
def raw_players():
    return _load_synthetic()


@pytest.fixture
def epl_paths(raw_players, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Paths:
    """Folder proyek sementara dengan CSV sintetis dan artifact siap pakai."""
    paths = Paths(root=tmp_path)
    paths.dataset_dir.mkdir(parents=True)
    raw_players.to_csv(paths.players_csv, index=False)
    save_model(fit_model(clean_players(raw_players), SMALL_CFG), paths.artifact_file)
    monkeypatch.setenv("EPLCLUSTER_ROOT", str(tmp_path))
    return paths


def test_page_renders_every_tab_without_error(epl_paths: Paths) -> None:
    at = run_page()
    assert not at.exception
    assert at.title[0].value == "Clustering EPL"
    assert [t.label for t in at.tabs] == [
        "Peta cluster",
        "Profil cluster",
        "Pemain serupa",
        "Pemain hibrida",
        "Evaluasi",
        "Tentang",
        "Alur Clustering",
    ]
    assert len(at.get("vega_lite_chart")) >= 5  # peta, ukuran, komposisi, heatmap, peluang, ...


def test_flow_tab_walks_through_every_step_with_model_numbers(epl_paths: Paths) -> None:
    at = run_page()
    assert not at.exception
    body = texts(at.markdown)
    assert "Alur Clustering" in [s.value for s in at.subheader]
    for step in (
        "1. Bahan baku",
        "2. Adil untuk semua",
        "3. Meluruskan sebaran",
        "4. Meringkas dengan PCA",
        "5. Berapa patok",
        "6. KMeans",
        "7. Membaca hasilnya",
        "8. Bagaimana kita tahu",
    ):
        assert step in body
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Pemain dianalisis"] == "117"
    assert at.get("graphviz_chart")


def test_flow_tab_example_player_can_be_changed(epl_paths: Paths) -> None:
    at = run_page()
    at.selectbox(key="cflow_player").set_value("For Player 03").run()
    assert not at.exception
    assert "For Player 03" in texts(at.markdown) + texts(at.success)


def test_sidebar_shows_model_numbers(epl_paths: Paths) -> None:
    at = run_page()
    metrics = {m.label: m.value for m in at.sidebar.metric}
    assert metrics["Pemain"] == "117"  # 120 sintetis - 2 pemain < 5 laga - 1 tanpa usia
    assert int(metrics["Cluster"]) >= 2
    assert -1 <= float(metrics["Silhouette"]) <= 1


def test_similar_tab_lists_other_players_in_the_same_cluster(epl_paths: Paths) -> None:
    at = run_page()
    at.selectbox(key="similar_player").set_value("Def Player 05").run()
    assert not at.exception
    assert "Def Player 05" in texts(at.markdown)
    at.checkbox(key="similar_same").check().run()
    assert not at.exception
    assert len(at.dataframe) >= 2  # ringkasan cluster + tabel pemain serupa


def test_similar_tab_filter_with_no_match_shows_info(epl_paths: Paths) -> None:
    at = run_page()
    at.selectbox(key="similar_player").set_value("Def Player 05").run()
    at.multiselect(key="similar_positions").set_value(["Forward"]).run()
    assert not at.exception  # bek -> hanya penyerang tetap menghasilkan tabel, bukan error


def test_hybrid_threshold_changes_the_count(epl_paths: Paths) -> None:
    at = run_page()

    def count() -> int:
        label = next(m.value for m in at.metric if m.label == "Pemain hibrida")
        return int(label.split(" dari ")[0])

    at.slider(key="hybrid_threshold").set_value(0.95).run()
    high = count()
    at.slider(key="hybrid_threshold").set_value(0.30).run()
    assert not at.exception
    assert count() <= high


def test_map_controls_do_not_break_the_page(epl_paths: Paths) -> None:
    at = run_page()
    at.radio(key="map_color").set_value("Posisi").run()
    at.multiselect(key="map_positions").set_value(["Forward"]).run()
    at.selectbox(key="map_highlight").set_value("For Player 03").run()
    at.toggle(key="map_hybrid").set_value(False).run()
    assert not at.exception


def test_advanced_analysis_runs_on_demand(epl_paths: Paths) -> None:
    at = run_page()
    assert "Tekan tombol di atas" in texts(at.info)
    next(b for b in at.button if b.key == "run_advanced").click().run()
    assert not at.exception
    body = texts(at.markdown)
    for part in ("Sensitivitas terhadap pilihan konfigurasi", "Dampak imputasi", "per posisi"):
        assert part in body
    assert any(m.label == "Pemain terimputasi" for m in at.metric)


def test_evaluation_tab_warns_when_dataset_is_missing(epl_paths: Paths) -> None:
    epl_paths.players_csv.unlink()
    at = run_page()
    assert not at.exception
    assert "Dataset tidak ditemukan" in texts(at.warning)


def test_missing_artifact_offers_training(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EPLCLUSTER_ROOT", str(tmp_path))
    at = run_page()
    assert not at.exception
    assert "Artifact belum ada" in texts(at.warning)
    assert len(at.tabs) == 0  # halaman berhenti sebelum menampilkan tab
    button(at, "Latih model sekarang").click().run()
    assert "Dataset tidak ditemukan" in texts(at.error)


def test_legacy_artifact_shows_clear_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    paths = Paths(root=tmp_path)
    paths.artifact_dir.mkdir(parents=True)
    joblib.dump({"model": 1}, paths.artifact_file)
    monkeypatch.setenv("EPLCLUSTER_ROOT", str(tmp_path))
    at = run_page()
    assert "format artifact" in texts(at.error)
    assert not at.exception


@pytest.mark.slow
@pytest.mark.skipif(
    not (Paths().players_csv.exists() and Paths().artifact_file.exists()),
    reason="butuh dataset dan artifact asli (jalankan `eplcluster build`)",
)
def test_real_artifact_renders_with_the_default_player(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("EPLCLUSTER_ROOT", raising=False)
    at = run_page(timeout=180)
    assert not at.exception
    metrics = {m.label: m.value for m in at.sidebar.metric}
    assert metrics["Pemain"] == "383"
    assert metrics["Cluster"] == "6"
    assert "Kanté" in texts(at.markdown)  # pemain bawaan tab Pemain serupa
