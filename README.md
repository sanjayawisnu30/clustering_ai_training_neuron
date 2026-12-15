# PELATIHAN_AI_NEURON

Kumpulan modul machine learning dari pelatihan, dengan satu dashboard Streamlit (hub) yang menampung semuanya.

## Struktur

```
PELATIHAN_AI_NEURON/
├── .venv/                  lingkungan Python (dipakai bersama)
├── kaggle.json             kredensial Kaggle (dipakai bersama, jangan di-commit)
├── requirements.txt        dependensi (dipakai bersama)
├── pyproject.toml          konfigurasi pytest dan ruff untuk hub
├── .streamlit/config.toml  tema dashboard
├── app/                    hub Streamlit
│   ├── main.py             entrypoint: navigasi antar modul
│   ├── hub.py              registry modul (modul, deskripsi, halaman-halamannya)
│   ├── dev_reload.py       memuat ulang paket modul otomatis bila kodenya berubah
│   ├── recommender_common.py   bagian bersama halaman recommender (muat model, warna)
│   ├── clustering_common.py    bagian bersama halaman clustering (muat model, warna)
│   ├── flow_view.py        isi tab "Alur Recommender System" (penjelasan visual)
│   ├── clustering_flow_view.py   isi tab "Alur Clustering" (penjelasan visual)
│   ├── bitcoin_common.py   bagian bersama halaman Bitcoin (muat laporan, latih ulang, warna)
│   ├── bitcoin_flow_view.py   isi tab "Alur Bitcoin LSTM" (penjelasan visual)
│   └── app_pages/
│       ├── home.py         beranda
│       ├── recommender.py  Recommender System: tab Rekomendasi user, User baru,
│       │                   Evaluasi, Tentang, Alur Recommender System
│       ├── clustering.py   Clustering EPL: tab Peta cluster, Profil cluster, Pemain serupa,
│       │                   Pemain hibrida, Evaluasi, Tentang, Alur Clustering
│       └── bitcoin.py      Bitcoin LSTM: tab Data & EDA, Prediksi, Evaluasi, Backtest, Tentang,
│                           Alur Bitcoin LSTM
├── tests/                  uji hub (AppTest)
├── recommender-system/     modul 1: recommender game Steam (paket `recsys`, CLI, tes, notebook)
└── clustering-epl/         modul 2: clustering gaya bermain pemain Premier League
                            (paket `eplcluster`, CLI, tes, notebook, laporan ringkas)
```

## Cara menjalankan

Semua perintah di bawah ditulis untuk **PowerShell di Windows** dan dijalankan dari folder root
project ini (`PELATIHAN_AI_NEURON`), kecuali disebut lain.

### Jalan cepat: kalau lingkungan, data, dan artifact sudah ada

Ini kondisi folder ini sekarang (ada `.venv/`, `recommender-system/dataset/`, dan
`recommender-system/artifacts/`):

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run app/main.py
```

Browser terbuka otomatis di <http://localhost:8501>. Di menu samping pilih **Recommender System**,
lalu gunakan tab **Rekomendasi user**, **User baru**, **Evaluasi**, **Tentang**,
atau **Alur Recommender System**. Hentikan dengan `Ctrl+C` di terminal.

### Dari nol (komputer baru)

Prasyarat: Python 3.11 atau lebih baru (project ini memakai 3.12). Akun Kaggle hanya diperlukan
bila dataset belum ada.

**1. Buat dan aktifkan lingkungan Python**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Prompt akan diawali `(.venv)` bila aktif. Aktivasi ini perlu diulang di setiap terminal baru.

**2. Pasang dependensi**

```powershell
pip install -r requirements.txt
```

**3. Siapkan kredensial Kaggle**

Di Kaggle: *Settings → API → Create New Token*, lalu simpan file `kaggle.json` yang terunduh di
folder root ini. File itu berisi kunci pribadi Anda: jangan dibagikan atau di-commit (sudah ada di
`.gitignore`).

**4. Unduh dataset ke `recommender-system/dataset/`**

```powershell
$k = Get-Content kaggle.json | ConvertFrom-Json
$env:KAGGLE_USERNAME = $k.username
$env:KAGGLE_KEY = $k.key
kaggle datasets download -d nikdavis/steam-store-games -p recommender-system/dataset --unzip
kaggle datasets download -d tamber/steam-video-games   -p recommender-system/dataset --unzip
```

Cara lain: jalankan sel unduh di notebook `recommender-system/notebooks/Recommender_System.ipynb`,
atau letakkan CSV-nya secara manual. Yang dibutuhkan program: `steam-200k.csv`, `steam.csv`, dan
`steam_description_data.csv`.

**5. Bangun artifact model**

```powershell
cd recommender-system
$env:PYTHONPATH = "src"
python -m recsys evaluate    # opsional, sekitar 25 detik: mencari bobot terbaik, menyimpan artifacts/tuning.json
python -m recsys build       # sekitar 20 detik: membuat artifacts/hybrid_artifacts.pkl
cd ..
```

Langkah ini bisa dilewati: halaman Recommender menyediakan tombol **Bangun artifact sekarang**
yang melakukan hal yang sama saat artifact belum ada.

**6. Jalankan dashboard**

```powershell
streamlit run app/main.py
```

### Rekomendasi dari terminal (tanpa dashboard)

Dari folder `recommender-system/`, dengan `$env:PYTHONPATH = "src"` aktif (atau setelah
`pip install -e recommender-system`, sehingga cukup menulis `recsys ...`):

```powershell
python -m recsys recommend --user 151603712 --top 10         # untuk user yang ada di data
python -m recsys recommend --games "Dota 2" "Portal 2"       # untuk user baru dari game favorit
python -m recsys evaluate                                    # evaluasi dan tuning bobot
python -m recsys build                                       # bangun ulang artifact
```

### Modul Clustering EPL

Data sudah ada di `clustering-epl/dataset/epl-2020-09-24.csv`. Dari folder `clustering-epl/`:

```powershell
cd clustering-epl
$env:PYTHONPATH = "src"
python -m eplcluster build                              # latih model, simpan artifacts/
python -m eplcluster similar --player "Kante" --top 10  # pemain dengan gaya bermain mirip
python -m eplcluster sensitivity                        # uji kekuatan hasil (sekitar 30 detik)
```

Di dashboard (`streamlit run app/main.py`) pilih **Clustering EPL**; tombol *Latih model sekarang*
membangun artifact bila belum ada. Penjelasan lengkap, hasil, dan keterbatasannya ada di
[clustering-epl/README.md](clustering-epl/README.md).

### Modul Bitcoin LSTM

Data sudah ada di `bitcoin-lstm/dataset/bitcoin_historical.csv`. Dari folder `bitcoin-lstm/`:

```powershell
cd bitcoin-lstm
$env:PYTHONPATH = "src"
python -m btclstm eda                    # kualitas data dan statistik return
python -m btclstm tune                   # tuning hyperparameter (Optuna), puluhan menit
python -m btclstm build                  # walk-forward + holdout + ensemble akhir, simpan artifacts/
python -m btclstm forecast               # prediksi 1..7 hari ke depan
python -m btclstm --quick build          # mode cepat (beberapa menit) untuk demo
```

Di dashboard (`streamlit run app/main.py`) pilih **Bitcoin LSTM**; tombol *Latih model* membangun
artifact bila belum ada (mode cepat untuk demo, penuh untuk hasil akhir). Halaman memuat artifact
tanpa TensorFlow. Penjelasan metodologi, hasil, dan keterbatasannya ada di
[bitcoin-lstm/README.md](bitcoin-lstm/README.md).

### Menjalankan notebook eksplorasi

Buka `recommender-system/notebooks/Recommender_System.ipynb` (atau
`clustering-epl/notebooks/Clustering_EPL.ipynb`, atau `bitcoin-lstm/notebooks/NeuralNetwork_Neuron.ipynb`
untuk Bitcoin LSTM) di VS Code dan pilih kernel dari
`.venv` (VS Code akan menawarkan memasang `ipykernel` bila belum ada). Notebook adalah catatan
eksplorasi; kode yang dijalankan rutin ada di paket `recsys`.

### Masalah yang sering muncul

| Gejala | Penyebab dan cara mengatasi |
|---|---|
| `Activate.ps1 cannot be loaded because running scripts is disabled` | Izinkan sekali: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`. Atau tanpa aktivasi: `.\.venv\Scripts\streamlit.exe run app/main.py`. |
| `streamlit is not recognized` | Lingkungan belum aktif. Jalankan `.\.venv\Scripts\Activate.ps1` di terminal itu. |
| Halaman menampilkan *Artifact belum ada* | Jalankan langkah 5, atau tekan **Bangun artifact sekarang**. |
| Halaman menampilkan *Dataset tidak ditemukan* | Jalankan langkah 4 dan pastikan `recommender-system/dataset/` berisi tiga CSV di atas. |
| `ImportError: cannot import name ...` atau port 8501 terpakai | Masih ada server lama yang berjalan. Hentikan: `Get-NetTCPConnection -LocalPort 8501 -State Listen \| ForEach-Object { Stop-Process -Id $_.OwningProcess -Force }`, lalu jalankan lagi. Perubahan kode paket biasanya dimuat ulang otomatis (`app/dev_reload.py`), tetapi server yang berjalan sebelum fitur itu ada perlu dimulai ulang sekali. |
| `CERTIFICATE_VERIFY_FAILED` saat `pip` atau `kaggle` | Jaringan kantor atau antivirus memeriksa HTTPS. Pasang sertifikat CA yang dipakai (`pip config set global.cert <jalur-sertifikat>`). Opsi `--trusted-host` mematikan verifikasi TLS, jadi pakai hanya bila Anda memahami risikonya. |
| Rekomendasi tidak berubah setelah `evaluate` | `evaluate` hanya menyimpan `tuning.json`. Jalankan `build` (atau tombol bangun ulang di sidebar dashboard) agar bobot baru dipakai. |

## Menambah modul ML baru

1. Buat folder modul (mis. `modul-baru/`) dengan paket, tes, dan README sendiri.
2. Buat satu atau beberapa halaman di `app/app_pages/` yang memanggil paket modul itu (tidak ada logika model di halaman).
3. Tambahkan satu `ModuleInfo` di `app/hub.py` dengan daftar `PageInfo`-nya. Navigasi (dikelompokkan per modul) dan beranda terbentuk otomatis.
4. Tambahkan uji halaman di `tests/` dan, bila perlu, tambahkan folder src modul ke `pythonpath` di `pyproject.toml`.

## Pengujian

```powershell
pytest                              # uji hub (root)
pytest -m "not slow"                # tanpa uji yang memakai dataset asli
cd recommender-system; pytest       # uji modul recommender
cd clustering-epl; pytest           # uji modul clustering
cd bitcoin-lstm; pytest             # uji modul Bitcoin (melatih model kecil, sekitar 1,5 menit)
ruff check . ; ruff check recommender-system ; ruff check clustering-epl ; ruff check bitcoin-lstm
```
