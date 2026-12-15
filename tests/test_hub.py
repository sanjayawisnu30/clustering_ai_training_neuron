"""Uji hub Streamlit tanpa browser memakai ``streamlit.testing.AppTest``."""

from __future__ import annotations

from pathlib import Path

import joblib
import pytest
from streamlit.testing.v1 import AppTest

from hub import MODULES
from recsys.artifacts import save_recommender
from recsys.config import Paths
from recsys.service import Recommender

from .conftest import USER_IDS

ROOT = Path(__file__).resolve().parents[1]
APP_DIR = ROOT / "app"
RECOMMENDER_PAGE = APP_DIR / "app_pages" / "recommender.py"


def run_script(path: Path, timeout: int = 60) -> AppTest:
    at = AppTest.from_file(str(path), default_timeout=timeout)
    at.run()
    return at


def run_page() -> AppTest:
    return run_script(RECOMMENDER_PAGE)


def texts(elements) -> str:
    return " ".join(str(e.value) for e in elements)


def button(at: AppTest, label: str):
    return next(b for b in at.button if b.label == label)


@pytest.fixture
def app_paths(recommender: Recommender, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Paths:
    paths = Paths(root=tmp_path)
    save_recommender(recommender, paths.artifact_file, {"note": "uji"})
    monkeypatch.setenv("RECSYS_ROOT", str(tmp_path))
    return paths


# ------------------------------------------------------------------------------ hub
def test_registry_is_consistent() -> None:
    page_keys = [page.key for module in MODULES for page in module.pages]
    assert len(page_keys) == len(set(page_keys))  # url_path harus unik di seluruh hub
    assert len({m.key for m in MODULES}) == len(MODULES)
    for module in MODULES:
        assert module.title and module.description
        assert module.pages, "modul harus punya minimal satu halaman"
        assert module.entry is module.pages[0]
        for page in module.pages:
            assert (APP_DIR / page.file).is_file(), f"halaman {page.file} tidak ada"
            assert page.title


def test_hub_entrypoint_shows_home_with_every_module() -> None:
    at = run_script(APP_DIR / "main.py")
    assert not at.exception
    assert at.title[0].value == "ML Lab"
    page_text = texts(at.subheader)
    for module in MODULES:
        assert module.title in page_text


# ----------------------------------------------------------------------- recommender
def test_page_renders_all_tabs_without_error(app_paths: Paths) -> None:
    at = run_page()
    assert not at.exception
    assert at.title[0].value == "Recommender System"
    assert len(at.tabs) == 5
    assert len(at.dataframe) >= 2  # tabel rekomendasi user + tabel bobot di sidebar


def test_user_tab_shows_recommendations_for_selected_user(app_paths: Paths) -> None:
    at = run_page()
    at.number_input(key="user_id").set_value(102).run()
    assert not at.exception
    assert "game dimainkan" in texts(at.markdown)
    assert "Beta Strike" in texts(at.markdown)  # game yang paling lama dimainkan user 102


def test_random_user_button_picks_a_known_user(app_paths: Paths) -> None:
    at = run_page()
    button(at, "Acak user").click().run()
    assert not at.exception
    assert at.number_input(key="user_id").value in USER_IDS


def test_new_user_tab_reacts_to_selection(app_paths: Paths) -> None:
    at = run_page()
    assert "Belum ada game dipilih" in texts(at.info)  # awal: hanya popularitas
    at.multiselect[0].set_value(["Alpha Quest", "Beta Strike"]).run()
    assert not at.exception
    assert "Belum ada game dipilih" not in texts(at.info)


def test_evaluation_tab_warns_when_dataset_missing(app_paths: Paths) -> None:
    at = run_page()
    assert "Dataset tidak ditemukan" in texts(at.warning)
    assert not at.exception


def test_missing_artifact_offers_build_and_reports_missing_dataset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RECSYS_ROOT", str(tmp_path))
    at = run_page()
    assert not at.exception
    assert "Artifact belum ada" in texts(at.warning)
    assert len(at.tabs) == 0  # halaman berhenti sebelum menampilkan tab
    button(at, "Bangun artifact sekarang").click().run()
    assert "Dataset tidak ditemukan" in texts(at.error)


def test_legacy_artifact_shows_clear_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    paths = Paths(root=tmp_path)
    paths.artifact_dir.mkdir(parents=True)
    joblib.dump({"R_full": 1}, paths.artifact_file)  # format lama dari notebook
    monkeypatch.setenv("RECSYS_ROOT", str(tmp_path))
    at = run_page()
    assert "format artifact" in texts(at.error)
    assert not at.exception


@pytest.mark.slow
@pytest.mark.skipif(
    not (Paths().user_csv.exists() and Paths().artifact_file.exists()),
    reason="butuh dataset dan artifact asli (jalankan `recsys build`)",
)
def test_evaluation_tab_renders_charts_on_real_data(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RECSYS_ROOT", raising=False)
    at = run_script(RECOMMENDER_PAGE, timeout=180)
    charts_before = len(at.get("vega_lite_chart"))  # grafik tab Alur sudah ada sebelum evaluasi
    next(b for b in at.button if b.label.startswith("Jalankan evaluasi")).click().run()
    assert not at.exception
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["User eval"] == "3.009"
    assert metrics["Tetangga terbaik"] == "5000"
    # evaluasi menambah 4 grafik: 2 batang + kurva tetangga + peta trade-off
    assert len(at.get("vega_lite_chart")) - charts_before == 4


# ---------------------------------------------------------------- tab alur
def weight_table(at: AppTest):
    """Tabel peringkat di bagian 'Manajer menggabungkan' (satu-satunya dengan kolom Peringkat)."""
    return next(df.value for df in at.dataframe if "Peringkat" in df.value.columns)


def slider_values(at: AppTest) -> list[int]:
    return [at.slider(key=f"flow_w{i}").value for i in range(4)]


def test_flow_tab_is_the_last_tab(app_paths: Paths) -> None:
    at = run_page()
    assert [t.label for t in at.tabs] == [
        "Rekomendasi user",
        "User baru",
        "Evaluasi",
        "Tentang",
        "Alur Recommender System",
    ]


def test_flow_tab_renders_every_section(app_paths: Paths) -> None:
    at = run_page()
    assert not at.exception
    assert "Alur Recommender System" in texts(at.subheader)
    body = texts(at.markdown)
    for part in (
        "1. Bahan baku",
        "2. Empat penasihat",
        "3. Menyamakan skala",
        "4. Manajer",
        "5. Coret",
        "6. Bagaimana kita tahu",
    ):
        assert part in body
    assert len(at.get("graphviz_chart")) == 1
    assert len(at.get("vega_lite_chart")) >= 10  # tabel mini + 8 batang skala + batang bertumpuk


def test_flow_sliders_start_at_model_weights(app_paths: Paths) -> None:
    at = run_page()
    assert slider_values(at) == [1, 1, 1, 2]
    assert "hasil rekomendasi resmi" in texts(at.caption)


def test_flow_popularity_only_weights_rank_by_popularity(app_paths: Paths) -> None:
    at = run_page()
    at.number_input(key="flow_user").set_value(100).run()
    for i, value in enumerate((5, 0, 0, 0)):
        at.slider(key=f"flow_w{i}").set_value(value)
    at.run()
    assert not at.exception
    assert weight_table(at).iloc[0]["Game"] == "Gamma Racer"  # paling populer yang belum dimainkan
    assert "hasil rekomendasi resmi" not in texts(at.caption)


def test_flow_zero_weights_warn_and_reset_restores(app_paths: Paths) -> None:
    at = run_page()
    for i in range(4):
        at.slider(key=f"flow_w{i}").set_value(0)
    at.run()
    assert not at.exception
    assert "Semua bobot nol" in texts(at.warning)
    button(at, "Kembalikan bobot model").click().run()
    assert slider_values(at) == [1, 1, 1, 2]
    assert "Semua bobot nol" not in texts(at.warning)


def test_flow_random_user_button(app_paths: Paths) -> None:
    at = run_page()
    at.button(key="flow_random").click().run()
    assert not at.exception
    assert at.number_input(key="flow_user").value in USER_IDS


def test_flow_tab_does_not_break_other_tabs(app_paths: Paths) -> None:
    """Interaksi di tab alur tidak boleh menghentikan tab lain (mis. lewat st.stop)."""
    at = run_page()
    for i in range(4):
        at.slider(key=f"flow_w{i}").set_value(0)
    at.run()
    assert len(at.tabs) == 5
    assert "Dataset tidak ditemukan" in texts(
        at.warning
    )  # tab Evaluasi (setelah tab alur) tetap tampil
    assert "Keterbatasan" in texts(at.subheader)  # tab Tentang tetap tampil
