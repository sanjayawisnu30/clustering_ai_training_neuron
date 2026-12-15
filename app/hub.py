"""Registry modul ML untuk hub.

Menambah modul baru = buat file halaman di ``app/app_pages/`` lalu tambahkan satu ``ModuleInfo`` di
``MODULES``. Beranda dan navigasi dibuat otomatis dari daftar ini. Satu modul boleh punya
beberapa halaman; halaman pertama adalah halaman utamanya.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PageInfo:
    """Satu halaman milik sebuah modul."""

    key: str  # dipakai sebagai url_path (unik di seluruh hub)
    title: str
    file: str  # jalur file halaman, relatif terhadap folder app/


@dataclass(frozen=True)
class ModuleInfo:
    """Satu modul ML yang ditampilkan di hub."""

    key: str
    title: str
    description: str
    pages: tuple[PageInfo, ...]

    @property
    def entry(self) -> PageInfo:
        """Halaman utama modul."""
        return self.pages[0]


MODULES: tuple[ModuleInfo, ...] = (
    ModuleInfo(
        key="recommender",
        title="Recommender System",
        description=(
            "Rekomendasi game Steam: hybrid popularitas, content-based, user-based CF, dan "
            "item-based CF. Rekomendasi per user, user baru dari game favorit, dan evaluasi."
        ),
        pages=(PageInfo("recommender", "Recommender System", "app_pages/recommender.py"),),
    ),
    ModuleInfo(
        key="clustering",
        title="Clustering EPL",
        description=(
            "Gaya bermain pemain Premier League: PCA + KMeans, peta cluster interaktif, "
            "pemain serupa, pemain berperan hibrida, dan uji kekuatan hasil."
        ),
        pages=(PageInfo("clustering", "Clustering EPL", "app_pages/clustering.py"),),
    ),
    ModuleInfo(
        key="bitcoin",
        title="Bitcoin LSTM",
        description=(
            "Prediksi harga Bitcoin dengan LSTM kuantil: EDA, prediksi 7 hari ke depan dengan "
            "interval, evaluasi walk-forward multi-seed, dan backtest vs buy and hold."
        ),
        pages=(PageInfo("bitcoin", "Bitcoin LSTM", "app_pages/bitcoin.py"),),
    ),
)
