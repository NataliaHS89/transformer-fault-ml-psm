# Klasifikasi Gangguan Trafo Daya: Machine Learning, Fitur Berbasis Fisika, dan Implikasi Keselamatan Proses

Tugas pengganti UAS, S2 Teknik FTUI (Manajemen Keselamatan Proses). Tanggal: 20 Desember 2026.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NataliaHS89/transformer-fault-ml-psm/blob/main/notebooks/01_transformer_fault_hybrid.ipynb)

## Latar Belakang Keselamatan Proses
Trafo daya adalah aset kritis. Kegagalan yang tidak terdeteksi dini dapat menyebabkan gangguan pasokan, kerusakan peralatan, dan bahaya kebakaran. Dalam kerangka manajemen keselamatan proses, pemantauan kondisi trafo berfungsi sebagai barrier deteksi dini yang mendukung integritas aset (mechanical integrity). Model prediksi mengubah informasi yang biasanya baru muncul setelah kegagalan terjadi (indikator lagging) menjadi peringatan dini (indikator leading).

## Tujuan
Menguji apakah fitur berbasis fisika (model termal, penuaan isolasi) dan sensor akustik meningkatkan deteksi gangguan trafo.

## Data
- Sumber: Transformer Fault Dataset (Kaggle, `programmer3/transformer-fault-dataset`), lisensi CC0.
- 9.076 sampel, 48 fitur numerik, tanpa nilai kosong.
- Enam kelas hampir seimbang (sekitar 1.512 sampel per kelas): Normal, Partial Discharge, Insulation Degradation, Mechanical Fault, Arcing Fault, Thermal Overheating.
- Kelompok fitur: akustik/getaran, termal/listrik, statistik sinyal, dan edge/jaringan (dipakai sebagai kontrol negatif).
- Data diunduh otomatis lewat `kagglehub` di dalam notebook, jadi tidak perlu mengunggah berkas.

## Metode
- Lima skenario fitur:
  - S1: fitur berbasis fisika saja.
  - S2: termal + listrik.
  - S3: termal + listrik + fisika.
  - S4: semua sensor (akustik + statistik sinyal).
  - S5: semua sensor + fisika.
- Tiga model: Logistic Regression, Random Forest, XGBoost.
- Evaluasi: 5-fold stratified cross-validation (F1-macro), uji-t berpasangan pada validasi silang berulang, dan SHAP untuk interpretasi.
- Fitur berbasis fisika: selisih suhu belitan-minyak, faktor percepatan penuaan isolasi (mengacu IEEE C57.91 / IEC 60076-7), indikator rugi tembaga (I²), dan indikator kelembapan-suhu.
- Catatan: fitur fisika di sini adalah masukan untuk model ML, bukan model fisika yang berdiri sendiri.

## Hasil Utama
- Fitur fisika tidak meningkatkan F1-macro (selisih sekitar -0,0007 hingga -0,0023; ukuran efek dapat diabaikan).
- Sensor akustik dan sinyal menaikkan F1-macro dari sekitar 0,72 menjadi sekitar 0,96 (p < 0,0001).
- Fitur akustik saja mencapai F1 sekitar 0,81. Fitur termal + listrik sekitar 0,72. Fitur edge/jaringan sekitar 0,16 (mendekati tebakan acak, sesuai fungsinya sebagai kontrol negatif).
- Fitur terpenting (SHAP, skenario S4): `vibration_level_mm_s`, `oil_temperature_c`, `winding_temperature_c`, `oil_moisture_ppm`.

Recall per kelas (Logistic Regression):

| Kelas | S3 (termal + listrik + fisika) | S4 (semua sensor) |
|---|---|---|
| Arcing Fault | 0,790 | 0,959 |
| Insulation Degradation | 0,598 | 0,921 |
| Mechanical Fault | 0,550 | 0,987 |
| Normal | 0,722 | 0,991 |
| Partial Discharge | 0,668 | 0,917 |
| Thermal Overheating | 0,966 | 0,974 |

![Confusion matrix S4](result/cm_S4.png)
![SHAP S4](result/shap_S4.png)

## Implikasi untuk Manajemen Keselamatan Proses (PSM)
- **Integritas aset:** pemantauan suhu, kelembapan, getaran, dan akustik berfungsi sebagai barrier deteksi dini untuk inspeksi dan perawatan berbasis kondisi.
- **Pilihan sensor menentukan kelas yang terlihat:** recall Mechanical Fault naik dari sekitar 0,55 menjadi sekitar 0,99 setelah sensor akustik/getaran ditambahkan.
- **Termal saja tidak cukup:** Thermal Overheating terdeteksi baik (recall sekitar 0,97), tetapi Mechanical Fault, Insulation Degradation, dan Partial Discharge lemah.
- **Dari lagging ke leading:** model klasifikasi dapat memberi peringatan sebelum kegagalan berkembang menjadi kejadian yang merugikan.
- **Interpretabilitas:** SHAP menunjukkan variabel mana yang mendorong prediksi, sehingga hasil dapat ditinjau oleh insinyur dan tidak diterima begitu saja.

## Keterbatasan
- Data publik kemungkinan bersifat sintetis (kelas hampir seimbang sempurna, kolom edge/jaringan yang tidak berkaitan dengan fisika trafo) dan belum divalidasi dengan data lapangan PLN. Hasil tidak boleh diklaim berlaku pada trafo di lapangan.
- Setiap sampel hanya memiliki satu label gangguan.
- Uji-t pada validasi silang berulang bersifat indikatif karena skor antar-lipatan tidak sepenuhnya independen.
- Fitur fisika yang dipakai sederhana (suhu belitan dipakai sebagai pendekatan suhu titik panas) dan tidak menggantikan model termal penuh.
- Nilai `oil_moisture_ppm` memiliki minimum 0, yang tidak realistis secara fisik dan perlu diperiksa pada data lapangan.

## Struktur Repositori
- `notebooks/01_transformer_fault_hybrid.ipynb`: notebook utama (dapat dijalankan dari atas ke bawah di Google Colab).
- `result/`: gambar (confusion matrix, SHAP) dan tabel hasil (`hasil_cv_semua_skenario.csv`, `recall_per_kelas.csv`, `uji_berpasangan.csv`).
- `requirements.txt`: daftar dependensi.

## Cara Menjalankan
1. Klik tombol **Open In Colab** di bagian atas.
2. Pilih **Runtime > Run all**. Data diunduh otomatis dari Kaggle, tanpa path lokal.
3. Untuk menjalankan di lingkungan lokal, instal dependensi dengan `pip install -r requirements.txt`.

## Lisensi Data
Dataset: CC0 (domain publik) dari Kaggle, `programmer3/transformer-fault-dataset`.
