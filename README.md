# Klasifikasi Gangguan Trafo: ML + Fitur First-Principle

Tugas pengganti UAS, S2 Teknik FTUI (MKP), 16 Desember 2026.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NataliaHS89/dga-transformer-ml/blob/main/01_dga_hybrid.ipynb)

## Tujuan
Menguji apakah fitur berbasis fisika (model termal, penuaan isolasi) dan sensor akustik meningkatkan deteksi gangguan trafo.

## Data
Transformer Fault Dataset (Kaggle, programmer3), lisensi CC0. 9.076 sampel, 48 fitur, 6 kelas seimbang (Normal, Partial Discharge, Insulation Degradation, Mechanical Fault, Arcing Fault, Thermal Overheating).

## Metode
- Lima skenario fitur (S1-S5): fisika saja, termal+listrik, termal+listrik+fisika, semua sensor, semua sensor+fisika.
- Tiga model: Logistic Regression, Random Forest, XGBoost.
- Evaluasi: 5-fold stratified CV (F1-macro), uji-t berpasangan pada CV berulang, SHAP.
- Fitur first-principle: selisih suhu belitan-minyak, faktor percepatan penuaan isolasi (IEEE C57.91 / IEC 60076-7), indikator rugi tembaga, dan indikator kelembapan-suhu.

## Hasil utama
- Fitur fisika tidak meningkatkan F1 (selisih -0,0007 hingga -0,0023; ukuran efek dapat diabaikan).
- Sensor akustik dan sinyal menaikkan F1-macro dari sekitar 0,72 ke sekitar 0,96 (p < 0,0001).
- Fitur akustik sendirian mencapai F1 0,809; termal+listrik 0,717; edge/jaringan 0,155 (kontrol negatif, mendekati tebakan acak).
- Recall Mechanical Fault naik dari 0,550 menjadi 0,987 (LogReg) saat sensor akustik ditambahkan.
- Fitur terpenting (SHAP, skenario S4): vibration_level_mm_s, oil_temperature_c, winding_temperature_c, oil_moisture_ppm.

| Kelas | Recall S3 (LogReg) | Recall S4 (LogReg) |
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
- **Keterbatasan:** data publik kemungkinan sintetis dan belum divalidasi dengan data lapangan, jadi hasil tidak boleh diklaim berlaku di lapangan.

## Keterbatasan
Data publik kemungkinan sintetis; belum divalidasi dengan data lapangan PLN. Setiap sampel hanya memiliki satu label gangguan. Uji-t pada validasi silang berulang bersifat indikatif karena skor antar-lipatan tidak independen penuh.

## Struktur repo
- `01_dga_hybrid.ipynb`: notebook utama
- `result/`: tabel hasil (CSV), gambar, dan `requirements.txt`

## Cara menjalankan
Klik tombol Colab di atas, lalu Runtime > Run all. Dependensi ada di `result/requirements.txt`.
