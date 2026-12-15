"""Uji ReloadGuard: modul yang berubah di disk harus dibuang dari sys.modules."""

from __future__ import annotations

import importlib
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from dev_reload import ReloadGuard, newest_mtime, purge_modules

PKG = "fakepkg_devreload"


@pytest.fixture
def fake_package(tmp_path: Path) -> Iterator[Path]:
    """Paket kecil di folder sementara yang bisa diimpor, dibersihkan setelah uji."""
    root = tmp_path / "src"
    (root / PKG).mkdir(parents=True)
    (root / PKG / "__init__.py").write_text("", encoding="utf-8")
    (root / PKG / "core.py").write_text("VERSION = 1\n", encoding="utf-8")
    sys.path.insert(0, str(root))
    importlib.invalidate_caches()
    try:
        yield root
    finally:
        sys.path.remove(str(root))
        for name in [m for m in sys.modules if m == PKG or m.startswith(PKG + ".")]:
            del sys.modules[name]


def loaded_seconds_ago(guard: ReloadGuard, seconds: float = 10.0) -> None:
    """Simulasikan modul yang sudah dimuat beberapa detik lalu (sebelum file diubah)."""
    guard.loaded_at = time.time() - seconds


def test_newest_mtime_empty_and_populated(tmp_path: Path, fake_package: Path) -> None:
    assert newest_mtime([tmp_path / "tidak-ada"]) == 0.0
    assert newest_mtime([fake_package]) > 0


def test_purge_only_removes_modules_under_roots(fake_package: Path) -> None:
    importlib.import_module(f"{PKG}.core")
    removed = purge_modules([fake_package])
    assert {PKG, f"{PKG}.core"} <= set(removed)
    assert PKG not in sys.modules
    assert "sys" in sys.modules and "pathlib" in sys.modules  # modul lain tidak tersentuh


def test_purge_respects_keep(fake_package: Path) -> None:
    importlib.import_module(f"{PKG}.core")
    removed = purge_modules([fake_package], keep=[f"{PKG}.core"])
    assert f"{PKG}.core" not in removed
    assert f"{PKG}.core" in sys.modules


def test_guard_is_quiet_when_nothing_changed(fake_package: Path) -> None:
    importlib.import_module(f"{PKG}.core")
    guard = ReloadGuard([fake_package], [fake_package])
    assert guard.check() == []
    assert f"{PKG}.core" in sys.modules


def test_guard_reloads_changed_package_and_new_code_is_visible(fake_package: Path) -> None:
    first = importlib.import_module(f"{PKG}.core")
    assert first.VERSION == 1
    guard = ReloadGuard([fake_package], [fake_package])
    loaded_seconds_ago(guard)

    core = fake_package / PKG / "core.py"
    core.write_text("VERSION = 2\nNEW_NAME = 'baru'\n", encoding="utf-8")

    removed = guard.check()
    assert f"{PKG}.core" in removed
    fresh = importlib.import_module(f"{PKG}.core")
    assert fresh.VERSION == 2
    assert fresh.NEW_NAME == "baru"  # nama yang baru ditambahkan kini bisa diimpor

    assert guard.check() == []  # tidak memuat ulang terus-menerus


def test_guard_watch_and_purge_roots_can_differ(tmp_path: Path, fake_package: Path) -> None:
    importlib.import_module(f"{PKG}.core")
    elsewhere = tmp_path / "lain"
    elsewhere.mkdir()
    guard = ReloadGuard([fake_package], [elsewhere])  # purge di folder lain: tidak ada yang dibuang
    loaded_seconds_ago(guard)
    (fake_package / PKG / "core.py").write_text("VERSION = 3\n", encoding="utf-8")
    assert guard.check() == []
    assert f"{PKG}.core" in sys.modules
