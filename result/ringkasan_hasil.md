# Ringkasan Hasil (dibuat otomatis oleh notebook)

Sumber data: berkas lokal (../data/Smart_Grid_Transformer_Fault_Dataset.csv)  
Ukuran data: 9076 sampel, 48 fitur, 6 kelas

## F1-macro 5-fold CV per skenario

| Kode | Skenario | LogReg | RF | XGB |
|---|---|---|---|---|
| S0 | Edge/jaringan (kontrol negatif) | 0.1552 | 0.1579 | 0.1566 |
| S1 | Fisika saja | 0.6789 | 0.6683 | 0.6561 |
| S2 | Termal+listrik | 0.7173 | 0.7061 | 0.6979 |
| S3 | Termal+listrik+fisika | 0.7150 | 0.7029 | 0.6973 |
| S4 | Termal+listrik+akustik+sinyal | 0.9581 | 0.9563 | 0.9539 |
| S5 | S4+fisika | 0.9574 | 0.9549 | 0.9543 |
| S6 | Akustik+sinyal saja | 0.8113 | 0.8118 | 0.7994 |

## Optimasi hyperparameter (S4)

| Model | Hyperparameter terbaik | F1 CV (data latih) | F1 data uji |
|---|---|---|---|
| LogReg | {'logisticregression__C': 0.1} | 0.9595 | 0.9575 |
| RF | {'n_estimators': 200, 'min_samples_leaf': 2, 'max_features': 'sqrt', 'max_depth': 20} | 0.9546 | 0.9563 |
| XGB | {'subsample': 0.7, 'n_estimators': 600, 'max_depth': 5, 'learning_rate': 0.03, 'colsample_bytree': 0.8} | 0.9570 | 0.9586 |

Model terbaik: **LogReg**, 5-fold CV F1-macro = 0.9611 ± 0.0024


## Missed detection dan false alarm (%), LogReg

| Kelas / indikator | S2 Termal+listrik | S3 Termal+listrik+fisika | S4 Termal+listrik+akustik+sinyal |
|---|---|---|---|
| Arcing Fault | 0.00 | 0.00 | 0.00 |
| Insulation Degradation | 0.33 | 0.33 | 0.40 |
| Mechanical Fault | 20.62 | 20.69 | 0.26 |
| Partial Discharge | 8.00 | 8.13 | 0.07 |
| Thermal Overheating | 0.00 | 0.00 | 0.00 |
| SEMUA GANGGUAN (missed detection) | 5.79 | 5.83 | 0.15 |
| Normal -> gangguan (false alarm) | 27.56 | 27.83 | 0.86 |

## Uji statistik terkoreksi (Nadeau & Bengio)

| Perbandingan | Arti | F1 awal | F1 akhir | Selisih | CI95 bawah | CI95 atas | p (uji-t biasa) | p (terkoreksi) | Signifikan (terkoreksi)? |
|---|---|---|---|---|---|---|---|---|---|
| S2 -> S3 | menambah fisika ke termal | 0.7164 | 0.7145 | -0.0020 | -0.0046 | 0.0007 | 0.0037 | 0.1323 | Tidak |
| S4 -> S5 | menambah fisika ke sensor lengkap | 0.9585 | 0.9580 | -0.0004 | -0.0015 | 0.0006 | 0.0625 | 0.3689 | Tidak |
| S2 -> S4 | menambah akustik+sinyal ke termal | 0.7164 | 0.9585 | 0.2420 | 0.2299 | 0.2541 | 0.0000 | 0.0000 | Ya |
| S6 -> S4 | menambah termal ke akustik+sinyal | 0.8124 | 0.9585 | 0.1460 | 0.1363 | 0.1557 | 0.0000 | 0.0000 | Ya |

## Learning curve S2 vs S3

| Model | n_per_kelas | F1_S2 | F1_S3 | Selisih_rata | Std_selisih | p_value |
|---|---|---|---|---|---|---|
| LogReg | 5 | 0.5686 | 0.5585 | -0.0101 | 0.0165 | 0.0323 |
| LogReg | 10 | 0.6235 | 0.6160 | -0.0075 | 0.0070 | 0.0010 |
| LogReg | 20 | 0.6672 | 0.6616 | -0.0056 | 0.0076 | 0.0134 |
| LogReg | 50 | 0.7003 | 0.6974 | -0.0030 | 0.0039 | 0.0114 |
| LogReg | 100 | 0.7149 | 0.7149 | -0.0001 | 0.0024 | 0.9288 |
| LogReg | 250 | 0.7241 | 0.7239 | -0.0002 | 0.0027 | 0.7917 |
| LogReg | 500 | 0.7282 | 0.7274 | -0.0008 | 0.0019 | 0.1305 |
| RF | 5 | 0.6047 | 0.5859 | -0.0188 | 0.0230 | 0.0068 |
| RF | 10 | 0.6349 | 0.6159 | -0.0190 | 0.0143 | 0.0002 |
| RF | 20 | 0.6795 | 0.6629 | -0.0166 | 0.0065 | 0.0000 |
| RF | 50 | 0.7001 | 0.6894 | -0.0107 | 0.0048 | 0.0000 |
| RF | 100 | 0.7108 | 0.7017 | -0.0090 | 0.0066 | 0.0001 |
| RF | 250 | 0.7140 | 0.7095 | -0.0045 | 0.0045 | 0.0017 |
| RF | 500 | 0.7152 | 0.7149 | -0.0003 | 0.0045 | 0.8054 |

## Deteksi anomali PCA tanpa label (% alarm), statistik SPE dan Hotelling T2

| Kelas / indikator | S2 SPE | S2 T2 | S4 SPE | S4 T2 |
|---|---|---|---|---|
| Arcing Fault | 3.84 | 91.14 | 4.76 | 100.00 |
| Insulation Degradation | 4.16 | 52.41 | 4.56 | 60.87 |
| Mechanical Fault | 2.51 | 5.16 | 4.63 | 77.53 |
| Partial Discharge | 2.51 | 15.14 | 4.16 | 93.06 |
| Thermal Overheating | 3.24 | 99.74 | 5.75 | 96.76 |
| SEMUA GANGGUAN (laju deteksi) | 3.25 | 52.70 | 4.77 | 85.64 |
| Normal uji -> alarm (false alarm) | 1.98 | 0.88 | 1.32 | 0.66 |

## Pengaruh pembuangan outlier PCA (S4)

| Model | Perlakuan | mean | std |
|---|---|---|---|
| LogReg | Dengan pembuangan outlier | 0.9574 | 0.0038 |
| LogReg | Tanpa pembuangan | 0.9581 | 0.0033 |
| XGB | Dengan pembuangan outlier | 0.9539 | 0.0025 |
| XGB | Tanpa pembuangan | 0.9539 | 0.0025 |

## 10 fitur terpenting (SHAP)

| Fitur | mean |SHAP| |
|---|---|
| vibration_level_mm_s | 0.7906 |
| oil_temperature_c | 0.6525 |
| winding_temperature_c | 0.5887 |
| oil_moisture_ppm | 0.3607 |
| peak_amplitude | 0.3050 |
| current_harmonic_thd_pct | 0.2961 |
| mfcc_10 | 0.2474 |
| dominant_frequency_hz | 0.2182 |
| acoustic_event_rate_hz | 0.2162 |
| voltage_unbalance_pct | 0.2128 |