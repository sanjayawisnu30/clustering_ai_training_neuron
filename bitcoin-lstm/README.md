# Bitcoin LSTM: prediksi harga dengan interval ketidakpastian

Memperkirakan **sebaran** harga penutupan Bitcoin (BTC-USD) 1 sampai 7 hari ke depan dengan LSTM
kuantil, lengkap dengan evaluasi walk-forward multi-seed, tuning hyperparameter, dan backtest
strategi sederhana. Kode rutin ada di paket Python `btclstm`; dashboard ada di hub Streamlit
(menu **Bitcoin LSTM**).

> Untuk pembelajaran, **bukan saran investasi**. Return harian Bitcoin sangat dekat dengan random
> walk; nilai utama model ini ada pada estimasi ketidakpastian, bukan pada tebakan arah.

## Struktur folder

```
bitcoin-lstm/
├── pyproject.toml            metadata paket, konfigurasi pytest dan ruff
├── src/btclstm/              paket
│   ├── config.py             lokasi file, ModelConfig (evaluasi), HyperParams (model)
│   ├── data.py               muat dan bersihkan CSV (format yfinance atau bersih), update data
│   ├── eda.py                kualitas data, statistik return, volatilitas, autokorelasi
│   ├── features.py           fitur harian dan target log-return kumulatif 1..horizon
│   ├── dataset.py            segmen walk-forward + holdout, embargo, scaler per fold
│   ├── model.py              LSTM kuantil, pinball loss, latih, prediksi (TensorFlow/Keras)
│   ├── tuning.py             tuning Optuna (hanya fold dev, holdout tidak disentuh)
│   ├── evaluation.py         skill, kalibrasi interval, akurasi median, backtest
│   ├── service.py            kelas BtcReport: tabel evaluasi, prediksi, backtest
│   ├── artifacts.py          simpan/muat laporan (tanpa TensorFlow)
│   ├── pipeline.py           alur data -> walk-forward -> ensemble akhir -> artifact
│   └── cli.py                perintah btclstm
├── tests/                    pytest (data sintetis, model kecil)
├── notebooks/                NeuralNetwork_Neuron.ipynb (eksplorasi lengkap: EDA, LSTM, tuning, backtest)
├── dataset/                  bitcoin_historical.csv (data mentah)
└── artifacts/                hasil build (btc_report.pkl, best_params.json, ensemble/, ...);
                              notebook/ berisi keluaran notebook (model, studi Optuna, ...)
```

## Persiapan

Lingkungan Python dan dependensi dikelola bersama seluruh project; ikuti
[README di folder induk](../README.md#cara-menjalankan). Ringkasnya, dari folder root:

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Data: `dataset/bitcoin_historical.csv` (harian, format yfinance atau CSV bersih dengan kolom
`Date, Open, High, Low, Close, Volume`). Untuk menambah data terbaru tersedia `btclstm update`
(butuh `pip install yfinance`, opsional).

## Pemakaian

Dari folder `bitcoin-lstm/` dengan lingkungan aktif. Tanpa `pip install -e .`, atur jalur paket:

```powershell
cd bitcoin-lstm
$env:PYTHONPATH = "src"

python -m btclstm eda                  # kualitas data, statistik return, hari ekstrem
python -m btclstm tune                 # tuning Optuna -> artifacts/best_params.json (puluhan menit)
python -m btclstm build                # walk-forward + holdout + ensemble akhir -> artifacts/
python -m btclstm evaluate             # tabel evaluasi (dari artifact)
python -m btclstm forecast             # prediksi 1..7 hari ke depan
python -m btclstm backtest --tau 0.5 --fee 0.001
python -m btclstm update               # tambah data terbaru dari yfinance (opsional)
python -m btclstm --quick build        # mode cepat (beberapa menit) untuk demo; bukan hasil akhir
```

Urutan yang disarankan: `tune` sekali, lalu `build`. `build` memakai `best_params.json` bila ada,
selain itu konfigurasi awal. Studi Optuna disimpan di `artifacts/optuna_btc.db` sehingga `tune`
yang terhenti bisa dilanjutkan.

Dari Python:

```python
from btclstm.artifacts import load_report
from btclstm.config import Paths

report = load_report(Paths().report_file)
report.summary_table()           # walk-forward dan holdout: skill, kalibrasi, akurasi
report.forecast_frame()          # harga prediksi (P05..P95) dan peluang naik, 7 hari ke depan
report.backtest_table(tau=0.5)   # strategi vs buy and hold
```

Notebook: buka `notebooks/NeuralNetwork_Neuron.ipynb` dengan kernel `.venv`. Data dibaca dari
`dataset/` dan keluaran disimpan di `artifacts/notebook/`; kode yang dijalankan rutin ada di paket
`btclstm`.

Dashboard: `streamlit run app/main.py` dari folder root, lalu pilih **Bitcoin LSTM**. Halaman memuat
artifact tanpa TensorFlow; tombol **Latih model** (mode cepat atau penuh) tersedia bila artifact
belum ada.

## Metodologi

1. **Fitur** (hanya informasi sampai hari ini): log-return Close, (High-Low)/Close,
   (Close-Open)/Open, perubahan log volume.
2. **Target**: log-return kumulatif 1..7 hari ke depan. Harga = `Close(t) x exp(prediksi)`.
   Log-return dipakai karena harga Bitcoin tidak stasioner.
3. **Model**: LSTM bertumpuk, keluaran `7 x 5` angka (kuantil 5/25/50/75/95% untuk tiap horizon),
   dilatih dengan pinball loss dan early stopping.
4. **Evaluasi tanpa kebocoran**: pembagian kronologis; 5 fold walk-forward (expanding window) di
   90% data awal dan holdout 10% terakhir; jeda (embargo) 7 hari antar train, validation, dan
   test; scaler hanya dari data train tiap fold.
5. **Tuning**: Optuna (TPE) pada fold walk-forward terbaru; holdout tidak dipakai.
6. **Multi-seed**: tiap fold dilatih ulang dengan beberapa seed; prediksi digabung sebagai ensemble
   (rata-rata kuantil) dan variasi antar seed dilaporkan.
7. **Metrik**:
   - *Skill* = `1 - pinball_model / pinball_baseline`, baseline = kuantil historis konstan.
   - *Cov90 / Cov50* = seberapa sering nilai aktual jatuh di interval 90% / 50% (target 0,90 / 0,50).
   - *MAE/naif* = MAE harga dari median dibagi MAE "harga tetap" (< 1 lebih baik).
   - *Arah benar* = ketepatan tanda naik/turun (acak = 0,50).
8. **Backtest**: beli bila peluang naik besok > ambang (bawaan 0,5), selain itu tunai; biaya 0,1% per
   perubahan posisi; data = prediksi out-of-sample semua fold dan holdout; pembanding buy and hold.

## Hasil

Dari `btclstm build` dengan hyperparameter hasil tuning (jendela 60 hari, 2 layer x 64 unit,
dropout 0,36, lr 0,0005), 3 seed per fold, 5 seed holdout, dan data sampai 2026-11-08
(sekitar 12 menit). Angka lengkap ada di tab **Evaluasi** dashboard atau `btclstm evaluate`.

| Segmen | Skill ensemble | Std skill antar seed | Cov90 | Cov50 | Arah benar h=1 |
|---|---|---|---|---|---|
| WF1 (2019-08 s/d 2020-10) | -0,002 | 0,000 | 0,86 | 0,55 | 0,50 |
| WF2 (2020-10 s/d 2022-01) | +0,011 | 0,001 | 0,89 | 0,49 | 0,53 |
| WF3 (2022-01 s/d 2023-03) | -0,003 | 0,001 | 0,87 | 0,51 | 0,48 |
| WF4 (2023-03 s/d 2024-06) | +0,047 | 0,006 | 0,92 | 0,59 | 0,52 |
| WF5 (2024-06 s/d 2025-08) | +0,045 | 0,002 | 0,91 | 0,53 | 0,50 |
| **Holdout** (2025-08 s/d 2026-11) | **+0,053** | 0,007 | **0,92** | **0,53** | 0,48 |

Pada holdout, skill per horizon turun dari +0,058 (1 hari) ke +0,035 (7 hari), dan interval 90%
berisi nilai aktual 91-93% dari waktu.

**Bacaan hasil**

- **Ada informasi pada ketidakpastian, bukan pada arah.** Interval prediksi sekitar 5% lebih baik
  daripada kuantil historis konstan di holdout, dan stabil antar seed (std <= 0,007). Namun MAE
  median terhadap "harga tetap" sekitar 1,00 (di holdout 1,003 pada h=1 dan 1,031 pada h=7) dan
  ketepatan arah 0,48, jadi median tidak lebih akurat daripada "harga besok = harga hari ini" dan
  arah tidak lebih baik daripada tebakan acak.
- **Dugaan sumber skill:** model menyesuaikan *lebar* interval dengan kondisi volatilitas
  (volatilitas bergerombol: autokorelasi |return| sekitar 0,2 pada EDA), bukan memprediksi arah.
  Ini interpretasi, belum diuji terpisah.
- **Tidak merata antar periode:** skill sekitar nol pada 2019-2023 (termasuk pasar turun 2022) dan
  positif pada 2023-2026. WF3-WF5 dipakai untuk tuning, jadi angka WF4 dan WF5 sedikit
  optimistis; **holdout** adalah angka yang tidak tercemar.
- **Kalibrasi baik, sedikit terlalu percaya diri di periode awal:** Cov90 0,86-0,89 pada WF1-WF3
  (target 0,90), lalu 0,91-0,92 pada periode berikutnya.
- **Implikasi:** gunakan keluaran sebagai gambaran sebaran harga dan risiko, bukan sinyal beli
  atau jual. Hasil backtest ada di tab **Backtest**; dengan ketepatan arah di bawah 0,5 wajar bila
  strategi tidak mengalahkan buy and hold.

## Keterbatasan

- Skill yang kecil atau berubah tanda antar fold berarti tidak ada bukti kemampuan prediksi di luar
  sebaran historis. Itu hasil yang wajar untuk return harian Bitcoin.
- Fold walk-forward terbaru dipakai untuk tuning sehingga skornya sedikit optimistis; angka paling
  jujur adalah **Holdout**.
- Rezim pasar berubah-ubah; satu periode holdout hanya satu sampel dari rezim tersebut.
- Backtest tanpa slippage, pajak, dan batas likuiditas. Tabel sensitivitas ambang bersifat
  eksploratif; memilih ambang terbaik dari sana berarti menyesuaikan strategi ke data.

## Pengujian

```powershell
cd bitcoin-lstm
pytest                    # semua uji (model kecil, sekitar 1,5 menit)
ruff check .
```

Uji halaman dashboard ada di `tests/test_bitcoin_page.py` di folder root (`pytest` dari root).
