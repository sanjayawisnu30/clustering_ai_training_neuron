"""Memuat ulang paket yang berubah selama server Streamlit berjalan.

Streamlit hanya membuang modul lama dari memori untuk file di folder ``app/``. Paket
``recsys`` ada di ``recommender-system/src`` (di luar itu), sehingga tanpa ini server yang sudah
lama berjalan tetap memakai versi lama paket setelah kodenya diubah. Gejalanya biasanya
``ImportError: cannot import name ...`` untuk nama yang baru ditambahkan.

``ReloadGuard`` mengingat kapan modul dimuat. Bila ada file sumber yang lebih baru, modul terkait
dibuang dari ``sys.modules`` sehingga impor berikutnya membaca file terbaru.
"""

from __future__ import annotations

import sys
import time
from collections.abc import Iterable, Sequence
from pathlib import Path


def newest_mtime(roots: Iterable[Path]) -> float:
    """Waktu ubah terbaru di antara semua file ``.py`` di bawah ``roots`` (0 bila kosong)."""
    return max((f.stat().st_mtime for root in roots for f in Path(root).rglob("*.py")), default=0.0)


def purge_modules(roots: Iterable[Path], keep: Iterable[str] = ()) -> list[str]:
    """Buang dari ``sys.modules`` semua modul yang file-nya ada di bawah ``roots``."""
    resolved = [Path(r).resolve() for r in roots]
    keep = set(keep) | {"__main__"}
    removed: list[str] = []
    for name, module in list(sys.modules.items()):
        file = getattr(module, "__file__", None)
        if name in keep or not file:
            continue
        try:
            path = Path(file).resolve()
        except OSError:
            continue
        if any(path.is_relative_to(root) for root in resolved):
            del sys.modules[name]
            removed.append(name)
    return removed


class ReloadGuard:
    """Mendeteksi file sumber yang lebih baru daripada saat modul dimuat, lalu membuang modulnya.

    Args:
        watch_roots: folder yang dipantau perubahannya (mis. ``recommender-system/src``).
        purge_roots: folder yang modulnya dibuang saat ada perubahan; biasanya juga folder
            aplikasi, karena modul di sana menyimpan rujukan ke kelas lama.
        keep: nama modul yang tidak boleh dibuang (mis. modul ini sendiri).
    """

    def __init__(
        self, watch_roots: Sequence[Path], purge_roots: Sequence[Path], keep: Iterable[str] = ()
    ) -> None:
        self.watch_roots = list(watch_roots)
        self.purge_roots = list(purge_roots)
        self.keep = tuple(keep)
        self.loaded_at = time.time()

    def check(self) -> list[str]:
        """Kembalikan nama modul yang dibuang (kosong bila tidak ada perubahan)."""
        if newest_mtime(self.watch_roots) <= self.loaded_at:
            return []
        removed = purge_modules(self.purge_roots, self.keep)
        self.loaded_at = time.time()
        return removed
