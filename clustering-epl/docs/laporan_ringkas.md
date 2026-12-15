# Gaya bermain pemain Premier League: ringkasan temuan

## Apa yang dikerjakan

Statistik 501 pemain lapangan Premier League (data per 24 September 2020) dikelompokkan secara otomatis
berdasarkan **cara mereka bermain**, bukan posisi resminya. Kiper tidak diikutkan karena statistiknya
berbeda. Pemain dengan kurang dari 5 laga juga dikeluarkan karena angkanya terlalu tidak stabil, sehingga
**383 pemain** dianalisis. Semua statistik dihitung **per penampilan**, supaya pemain senior tidak otomatis
tampak "lebih hebat" hanya karena bermain lebih lama. Posisi pemain **tidak** dipakai dalam pengelompokan.

## Enam tipe pemain yang ditemukan

| Tipe | Jumlah | Ciri utama | Contoh pemain representatif |
|---|---|---|---|
| Playmaker / gelandang serang | 76 | Banyak menciptakan peluang, assist, umpan terobosan | Jack Grealish, Bernardo Silva, Manuel Lanzini |
| Perebut bola | 117 | Banyak tekel dan intersepsi, jarang mencetak gol | Isaac Hayden, Mario Lemina, Jack Cork |
| Penyerang dengan sedikit laga | 35 | Statistik duel tampak tinggi, tetapi itu nilai pengisi (lihat peringatan di bawah) | Callum Robinson, Ivan Cavaleiro |
| Bek tengah klasik | 67 | Sundulan, clearance, duel udara | Federico Fernández, Ben Mee, Lewis Dunk |
| Pencetak gol | 49 | Banyak gol, sering terjebak offside | Danny Ings, Marcus Rashford, Gabriel Jesus |
| Pengumpan silang / pemain sayap | 39 | Banyak umpan silang dan akurat | Max Meyer, Joseph Willock |

Nama tipe adalah tafsiran dari ciri statistik tiap kelompok. Nomor kelompok yang dihasilkan komputer bisa
berubah antar pelatihan ulang.

## Seberapa bisa dipercaya?

**Cukup kuat untuk gambaran besar, bukan untuk membedakan pemain satu per satu.**

- **Batas antar kelompok tidak tegas.** Skor pemisahan kelompok hanya 0,23 dari maksimum 1. Gaya bermain
  pemain berupa spektrum: banyak pemain berada di antara dua tipe. Sekitar 16 pemain (4%) jelas berperan
  hibrida, mis. Cheikhou Kouyaté, Tanguy Ndombele, dan Ilkay Gündogan, dan jumlah sebenarnya kemungkinan lebih banyak.
- **Hasil stabil terhadap sebagian besar keputusan teknis.** Mengubah batas jumlah laga, ambang pembuangan
  fitur kembar, target informasi, atau pengacakan awal hanya sedikit mengubah pengelompokan (kesesuaian
  0,86 sampai 1,00 dari maksimum 1).
- **Bek dan gelandang paling bisa dipercaya.** Pada bek, analisis per posisi menemukan dua peran yang
  masuk akal: bek sayap (Luke Shaw, Joe Bryan) dan bek tengah (Lewis Dunk, Jonny Evans).

## Satu peringatan penting: data penyerang

Statistik seperti duel, duel udara, umpan terobosan, dan akurasi umpan silang **hampir tidak tercatat
untuk penyerang**: 89 dari 93 penyerang (96%) tidak punya datanya, sehingga diisi dengan nilai tengah
seluruh pemain. Akibatnya:

- pemisahan **di antara penyerang** (dua dari enam tipe di atas) tidak bisa dibaca sebagai perbedaan gaya
  bermain yang sebenarnya. Sebagian mencerminkan jumlah laga dan nilai pengisi;
- bila delapan statistik itu dibuang, pengelompokan berubah cukup besar (kesesuaian hanya 0,53) dan jumlah
  kelompok turun menjadi 5.

Pilihan yang disarankan sebelum hasil dipakai untuk keputusan nyata: membuang statistik tersebut dari model
(opsi `--no-advanced-stats` sudah tersedia), atau memperoleh data lengkap untuk penyerang.

## Cara memakainya

- **Dashboard** (`streamlit run app/main.py`, menu *Clustering EPL*): peta pemain interaktif, profil tiap
  tipe, pencarian pemain serupa (mis. pemain yang bermain mirip N'Golo Kanté: Mario Lemina, Luka
  Milivojevic, Fred, Fabinho), daftar pemain hibrida, dan uji kekuatan hasil.
- **Terminal**: `python -m eplcluster similar --player "Kante"`, dan perintah lain di README modul.

## Keterbatasan lain

- Data adalah potret satu waktu dengan statistik **karier total**, bukan performa musim tertentu.
- Statistik pertahanan lanjutan (duel, intersepsi) tidak memperhitungkan seberapa kuat tim pemain atau
  perannya dalam taktik.
- Pengelompokan hanya mendeskripsikan kemiripan statistik. Ia tidak menilai kualitas pemain.
