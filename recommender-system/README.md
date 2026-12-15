# Recommender System: Game Steam

Sistem rekomendasi game Steam (hybrid popularitas + content-based + user-based CF + item-based CF), dibuat untuk keperluan pembelajaran. Kode rutin ada di paket Python `recsys`; notebook hanya catatan eksplorasi.

## Struktur folder

```
PELATIHAN_AI_NEURON/
├── .venv/                        lingkungan Python (dipakai bersama)
├── kaggle.json                   kredensial Kaggle (dipakai bersama, jangan di-commit)
├── requirements.txt              dependensi (dipakai bersama)
├── .gitignore
└── recommender-system/
    ├── pyproject.toml            metadata paket, konfigurasi pytest dan ruff
    ├── src/recsys/               paket
    │   ├── config.py             lokasi file dan hyperparameter
    │   ├── data.py               muat, bersihkan, merge data Steam
    │   ├── features.py           kemiripan konten antar game
    │   ├── models/               popularity, content, user_cf, item_cf
    │   ├── hybrid.py             normalisasi dan penggabungan skor
    │   ├── evaluation.py         split train/test, metrik, tuning
    │   ├── service.py            kelas Recommender
    │   ├── artifacts.py          simpan/muat artifact
    │   ├── pipeline.py           alur data -> recommender
    │   └── cli.py                perintah recsys
    ├── tests/                    pytest
    ├── notebooks/                Recommender_System.ipynb (eksplorasi)
    ├── dataset/                  data mentah Kaggle
    └── artifacts/                hasil build (hybrid_artifacts.pkl, tuning.json)
```

## Persiapan

Panduan lengkap dari nol (lingkungan Python, kredensial dan unduhan dataset Kaggle, membangun
artifact, menjalankan dashboard, dan pemecahan masalah) ada di
[README di folder induk](../README.md#cara-menjalankan). Ringkasnya, dari folder root:

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Data yang dibutuhkan ada di `dataset/`: `steam-200k.csv`, `steam.csv`, dan `steam_description_data.csv`
dari [Steam Store Games](https://www.kaggle.com/datasets/nikdavis/steam-store-games) dan
[Steam Video Games](https://www.kaggle.com/datasets/tamber/steam-video-games).

## Pemakaian

Jalankan dengan lingkungan aktif; perintah di bawah dimulai dari folder root. Tanpa
`pip install -e .` (opsional, agar perintah `recsys` tersedia di mana saja), atur dahulu jalur
paketnya:

```powershell
cd recommender-system
$env:PYTHONPATH = "src"

python -m recsys evaluate                                  # split train/test, tuning bobot, laporan; menyimpan artifacts/tuning.json
python -m recsys build                                     # bangun artifacts/hybrid_artifacts.pkl (memakai tuning.json bila ada)
python -m recsys recommend --user 151603712 --top 10       # rekomendasi untuk user di data
python -m recsys recommend --games "Dota 2" "Portal 2"     # rekomendasi untuk user baru dari game favorit
```

Setelah `pip install -e .`, cukup `recsys evaluate`, `recsys build`, dan seterusnya.

Dari Python:

```python
from recsys.artifacts import load_recommender
from recsys.config import Paths

rec = load_recommender(Paths().artifact_file)
rec.recommend(151603712, top_n=10)
rec.recommend_from_games(["Dota 2", "Portal 2"])

# Penjelasan: rincian skor tiap komponen, dan saran tiap komponen yang berdiri sendiri
exp = rec.explain(151603712, top_n=10)          # raw, normalized, contribution per game
exp_whatif = rec.explain(151603712, weights=(5, 0, 0, 0))   # bobot sendiri (what-if)
rec.recommend_by_component(151603712, top_n=5)
```

## Dashboard

Dashboard ada di hub ML di root project (`app/`), bukan di folder ini, karena nanti akan ada modul ML lain. Halaman recommender memanggil paket `recsys`; lihat README di root untuk cara menjalankannya.

## Pengujian dan kualitas kode

```
pytest                # semua uji, termasuk regresi pada dataset asli (sekitar 20 detik)
pytest -m "not slow"  # hanya uji cepat (data sintetis)
ruff check .          # lint
ruff format .         # format
```

Uji regresi memastikan paket mereproduksi angka di notebook (3.009 user eval, bobot hybrid 0,2/0,2/0,2/0,4, 5000 tetangga, HitRate@10 sekitar 58%).

## Hasil singkat

(Seed 42, data test, K=10, hanya user dengan >= 3 game; selengkapnya di notebook atau `recsys evaluate`.)

| Model | HitRate@10 | NDCG@10 | Coverage@10 |
|---|---|---|---|
| Popularitas | 48% | 0,212 | 1,2% |
| Content-based | 16% | 0,062 | 48% |
| User-based CF (k=5000) | 55% | 0,254 | 4,6% |
| Item-based CF | 48% | 0,216 | 47% |
| **Hybrid** | **58%** | **0,282** | **33%** |

## Keterbatasan

- Evaluasi hanya mencakup user dengan >= 3 game (sekitar 28% user). Kualitas untuk user 1-2 game belum terukur.
- Split train/test acak karena data tidak punya timestamp; bobot dituning pada satu split validation.
- Coverage merge nama game antar dataset sekitar 77% (pencocokan nama persis setelah normalisasi).
- Artifact memakai pickle: hanya muat file yang Anda buat sendiri.

## Rencana lanjutan

- Evaluasi user dengan riwayat sedikit.
- Profil konten user (pengganti seed tunggal), TF-IDF, dan `short_description`.
- Perbaikan pencocokan nama game (alias atau fuzzy matching); `merge_sources(..., dedupe_catalog=True)` sudah tersedia.
