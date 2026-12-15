# Clustering EPL: gaya bermain pemain Premier League

Mengelompokkan pemain lapangan Premier League berdasarkan gaya bermain (PCA + KMeans), lengkap dengan
pencarian pemain serupa, pemain berperan hibrida, dan uji kekuatan hasil. Kode rutin ada di paket
Python `eplcluster`; notebook hanya catatan eksplorasi. Ringkasan non-teknis ada di
[docs/laporan_ringkas.md](docs/laporan_ringkas.md).

## Struktur folder

```
clustering-epl/
├── pyproject.toml            metadata paket, konfigurasi pytest dan ruff
├── src/eplcluster/           paket
│   ├── config.py             lokasi file, nama kolom, hyperparameter (ModelConfig)
│   ├── data.py               muat dan bersihkan data pemain
│   ├── features.py           fitur per penampilan, seleksi fitur redundan
│   ├── model.py              pipeline (PowerTransformer, clip, PCA, KMeans), evaluasi dan pemilihan k
│   ├── service.py            kelas ClusterModel: pemain serupa, hibrida, profil, ringkasan
│   ├── analysis.py           sensitivitas, dampak imputasi, clustering per posisi
│   ├── artifacts.py          simpan/muat artifact
│   ├── pipeline.py           alur data -> model -> artifact
│   └── cli.py                perintah eplcluster
├── tests/                    pytest (data sintetis; uji regresi memakai dataset asli)
├── notebooks/                Clustering_EPL.ipynb (eksplorasi lengkap)
├── docs/                     laporan ringkas
├── dataset/                  epl-2020-09-24.csv (data mentah)
└── artifacts/                hasil build (cluster_artifacts.pkl, epl_clusters.csv, ...)
```

## Persiapan

Lingkungan Python dan dependensi dikelola bersama seluruh project; ikuti
[README di folder induk](../README.md#cara-menjalankan). Ringkasnya, dari folder root:

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Data: `dataset/epl-2020-09-24.csv` (statistik pemain Premier League per 24 September 2020).

## Pemakaian

Dari folder `clustering-epl/` dengan lingkungan aktif. Tanpa `pip install -e .`, atur jalur paket:

```powershell
cd clustering-epl
$env:PYTHONPATH = "src"

python -m eplcluster build                          # latih model, simpan artifacts/
python -m eplcluster profile --raw                  # ringkasan tiap cluster
python -m eplcluster similar --player "Kante" --top 10     # pemain dengan gaya mirip (aksen/huruf besar bebas)
python -m eplcluster similar --player "Grealish" --same-cluster
python -m eplcluster hybrid --threshold 0.6         # pemain berperan hibrida
python -m eplcluster evaluate                       # metrik tiap k tanpa menyimpan
python -m eplcluster sensitivity                    # seberapa kuat hasil terhadap pilihan konfigurasi
python -m eplcluster by-position                    # clustering terpisah per posisi
python -m eplcluster --no-advanced-stats build      # tanpa statistik lanjutan (lihat catatan di bawah)
```

Dari Python:

```python
from eplcluster.artifacts import load_model
from eplcluster.config import Paths

model = load_model(Paths().artifact_file)
model.summary()                              # ringkasan otomatis tiap cluster
model.similar_players("Kante", top_n=10)     # pemain serupa
model.hybrid_players(threshold=0.6)          # pemain hibrida
model.membership("Gundogan")                 # peluang tiap cluster
```

Dashboard: `streamlit run app/main.py` dari folder root, lalu pilih **Clustering EPL**.

## Pipeline

1. **Cleaning**: kiper dibuang; kolom tembakan dibuang (tidak dicatat untuk bek); `Last man tackles` kosong = 0;
   statistik lanjutan yang kosong diisi median seluruh pemain (bukan per posisi).
2. **Fitur**: pemain minimal 5 laga; semua hitungan dibagi `Appearances`; fitur dengan |korelasi| > 0,9 dibuang.
   `Position`, `Name`, `Age`, `Appearances` bukan fitur.
3. **Transformasi**: Yeo-Johnson, dipotong di +-3; **PCA** sampai 80% variance.
4. **KMeans** pada ruang PCA. k dipilih dari rata-rata peringkat silhouette, DBI, Calinski-Harabasz, dan stabilitas
   pada rentang 5-8 (lebih banyak dari jumlah posisi).

## Hasil dan keterbatasan

- k = 6, 383 pemain, silhouette 0,23. Hasil di `notebooks/` dan di paket identik (diuji di `tests/test_regression.py`).
- Silhouette rendah: gaya bermain berupa kontinum. Perlakukan cluster sebagai kecenderungan.
- **Statistik lanjutan tidak tercatat untuk penyerang**: 89 dari 93 penyerang (96%) terimputasi, jadi delapan fitur itu
  konstan untuk hampir semua penyerang. Fitur konstan ini membedakan penyerang dari yang lain (bentuk halus
  kebocoran posisi) dan pemisahan di antara penyerang bergantung padanya. Membuangnya (`--no-advanced-stats`)
  mengubah hasil cukup besar (ARI 0,53 terhadap hasil sekarang, k jadi 5). Ini keputusan yang belum diambil sebagai bawaan.
- Terhadap batas laga, ambang korelasi, variance PCA, dan seed, hasil stabil (ARI 0,86-1,00).

## Pengujian

```powershell
cd clustering-epl
pytest                    # semua uji (termasuk regresi pada dataset asli bila ada)
pytest -m "not slow"      # tanpa uji yang memakai dataset asli
ruff check .
```
