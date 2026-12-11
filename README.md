# Klasifikasi dan Deteksi Anomali Gangguan Trafo Daya: *Machine Learning*, Fitur Berbasis Fisika, dan Implikasi Keselamatan Proses

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NataliaHS89/transformer-fault-ml-psm/blob/main/notebooks/01_transformer_fault_hybrid.ipynb)

**Tugas Pengganti UAS — Analisa Desain Keselamatan Proses (ADKP)**
Program Studi Manajemen Keselamatan Proses, Departemen Teknik Kimia, Fakultas Teknik Universitas Indonesia

| | |
|---|---|
| Nama | Natalia HS |
| NPM | 2506564235 |
| Dosen | Ir. Riezqa Andika, S.T., Ph.D. |
| Pendekatan | *Machine Learning* (*supervised*: klasifikasi; *unsupervised*: deteksi anomali PCA) + fitur berbasis fisika |

---

## 1. Latar Belakang Keselamatan Proses
Trafo daya berisolasi minyak menyimpan minyak mineral dalam jumlah besar di dekat sumber energi listrik tinggi. Kegagalan isolasi yang tidak terdeteksi dapat berkembang menjadi busur internal, tangki pecah, dan kebakaran minyak. Dalam kerangka manajemen keselamatan proses (PSM), pemantauan kondisi (*condition monitoring*) berperan sebagai **elemen deteksi pada *barrier* preventif** dan mendukung elemen *mechanical integrity*.

```mermaid
flowchart LR
    A1[Degradasi isolasi] --> B
    A2[Overheating termal] --> B
    A3[Partial discharge] --> B
    A4[Arcing] --> B
    A5[Gangguan mekanis] --> B
    B["Barrier preventif:<br/>condition monitoring<br/>(model ini = elemen DETEKSI)"] --> T((Top event:<br/>kegagalan isolasi /<br/>busur internal))
    T --> M["Barrier mitigatif:<br/>proteksi listrik, fire wall,<br/>sistem pemadam"]
    M --> C1[Kebakaran minyak]
    M --> C2[Ledakan / tangki pecah]
    M --> C3[Padam & kehilangan pasokan]
    M --> C4[Pencemaran minyak]
```

> Model ML hanya mengisi elemen **deteksi**. Sebuah *barrier* baru lengkap bila ada deteksi → keputusan → tindakan. Model ini juga belum dapat dianggap *Independent Protection Layer* karena belum divalidasi dengan data lapangan.

## 2. Pertanyaan Penelitian
1. Sensor mana yang paling menentukan kemampuan model mengenali enam kondisi trafo?
2. Apakah fitur berbasis fisika menambah kinerja, termasuk saat data latih sedikit?
3. Berapa banyak gangguan yang lolos terbaca Normal (*missed detection*), dan dapatkah gangguan dideteksi tanpa label?

## 3. Data
- **Sumber:** *Transformer Fault Dataset* (Kaggle, `programmer3/transformer-fault-dataset`), lisensi **CC0**. Salinan ada di `data/Smart_Grid_Transformer_Fault_Dataset.csv`.
- 9.076 sampel, 48 fitur numerik, 6 kelas hampir seimbang (Normal, Partial Discharge, Insulation Degradation, Mechanical Fault, Arcing Fault, Thermal Overheating).
- Kelompok fitur: termal/listrik (10), akustik/getaran (24), statistik sinyal (9), *edge*/jaringan (5, dipakai sebagai **kontrol negatif**).

## 4. Metode
| Tahap | Isi | Keterangan |
|---|---|---|
| Pemeriksaan & EDA | nilai kosong, duplikat, distribusi kelas, boxplot, matriks korelasi | 
| Rekayasa fitur fisika | ΔT, faktor penuaan isolasi (F<sub>AA</sub>, IEEE Std C57.91-2011), I², interaksi kadar air–suhu | *first principle* sebagai fitur |
| Seleksi fitur | ANOVA F + `SelectKBest` di dalam *pipeline* | 
| *Preprocessing* | standardisasi; deteksi *outlier* PCA per kelas (hanya pada data latih) | 
| Skenario sensor | S0–S6 × LogReg / Random Forest / XGBoost, 5-fold *stratified* CV | 
| Optimasi *hyperparameter* | `GridSearchCV` / `RandomizedSearchCV` pada data latih, evaluasi sekali pada data uji | 
| Analisis keselamatan | *missed detection* (gangguan → Normal) dan *false alarm* | PSM |
| Uji statistik | *corrected resampled t-test* (Nadeau & Bengio, 2003) | 
| *Learning curve* | S2 vs S3 pada 5–500 sampel per kelas | 
| Deteksi anomali tanpa label | PCA dilatih hanya dengan data Normal; statistik SPE (*reconstruction error*) dan Hotelling T², ambang rata-rata + 3 SD | 
| Interpretasi | SHAP global dan per kelas | 

Skenario fitur:

| Kode | Fitur |
|---|---|
| S0 | *edge*/jaringan saja (kontrol negatif) |
| S1 | fisika saja |
| S2 | termal + listrik |
| S3 | S2 + fisika |
| S4 | termal + listrik + akustik + statistik sinyal |
| S5 | S4 + fisika |
| S6 | akustik + statistik sinyal saja |

### Lingkup Metode Analisis
Tidak semua pendekatan pemodelan digunakan dalam proyek ini. Pemilihan metode didasarkan pada struktur data yang memiliki variabel target kategorikal (enam kondisi trafo) dan bersifat statis (tanpa dimensi waktu):

| Pendekatan | Penerapan | Keterangan |
|---|---|---|
| Pengolahan Data & Pemrograman Python | Diterapkan | Digunakan pada keseluruhan alur kerja pemrograman, meliputi pandas, numpy, pembuatan fungsi, perulangan (looping), serta visualisasi data. |
| Analisis risiko Monte Carlo | Tidak diterapkan | Metode Monte Carlo membutuhkan distribusi probabilitas variabel input serta model konsekuensi, sedangkan dataset yang tersedia tidak memuat data frekuensi kejadian maupun dampaknya. |
| Alur Kerja *Machine Learning* | Diterapkan | Mencakup penerapan *supervised* dan *unsupervised learning*, pembagian data (*train-test split*), validasi silang (*cross-validation*), serta proses standardisasi fitur. |
| Pemodelan Klasifikasi | Diterapkan (inti) | Menggunakan algoritma *Logistic Regression, Random Forest,* dan *XGBoost*, yang dievaluasi dengan *confusion matrix* dan F1-macro, serta didukung seleksi fitur, dan optimasi *hyperparameter* |
| Pemodelan Regresi | Sebagian | Model regresi tidak relevan karena variabel target bersifat kategorikal; namun, tahapan kerja pada minggu ke-5 (seleksi fitur berbasis korelasi, optimasi *hyperparameter*, dan *cross-validation*) tetap diadopsi. |
| Analisis deret waktu (*time series*) | Tidak diterapkan | Dataset tidak memiliki informasi waktu (*timestamp*), sehingga mengasumsikan urutan baris data sebagai urutan kronologis akan menghasilkan analisis yang keliru. |
| Deteksi anomali (*Anomaly Detection*) | Diterapkan dan diperluas | Meliputi identifikasi *outlier* menggunakan PCA pada tahap prapemrosesan (*preprocessing*) serta deteksi anomali berbasis data kondisi Normal, dengan mengombinasikan metrik SPE dan Hotelling T² |

## 5. Hasil Utama
> Angka diambil dari `result/ringkasan_hasil.md` yang dibuat otomatis oleh notebook.

**F1-macro, 5-fold stratified CV**

| Kode | Skenario | LogReg | RF | XGB |
|---|---|---|---|---|
| S0 | Edge/jaringan (kontrol negatif) | 0,155 | 0,158 | 0,157 |
| S1 | Fisika saja | 0,679 | 0,668 | 0,656 |
| S2 | Termal + listrik | 0,717 | 0,706 | 0,698 |
| S3 | Termal + listrik + fisika | 0,715 | 0,704 | 0,697 |
| S4 | Termal + listrik + akustik + sinyal | **0,958** | 0,956 | 0,954 |
| S5 | S4 + fisika | 0,957 | 0,955 | 0,954 |
| S6 | Akustik + sinyal saja | 0,811 | 0,812 | 0,799 |

**Model final:** Logistic Regression ter-tuning (C = 0,1) pada S4, F1-macro 5-fold CV = 0,9611 ± 0,0024.

**Temuan utama**
1. **Keragaman sensor lebih berpengaruh daripada pemilihan algoritma.** Penambahan modalitas akustik dan sinyal (S2 → S4) meningkatkan skor F1 secara signifikan sebesar +0,242 (95% CI: 0,230–0,254; p terkoreksi < 0,0001), sedangkan perbedaan performa antaralgoritma pada skenario yang sama tergolong kecil (selisih antarmodel ≤ 0,02).
2. **Fitur fisika berperan sebagai validasi fisis (sanity check), bukan peningkat akurasi.** Penambahan fitur fisika tidak memberikan peningkatan kinerja yang berarti, baik pada keseluruhan data (S2 → S3: −0,002; p terkoreksi 0,13) maupun pada skenario ukuran sampel terbatas (*learning curve* 5–500 sampel per kelas). Namun, fitur ini tetap bernilai sebagai indikator kewajaran fisis misalnya, faktor penuaan > 1 secara konsisten hanya terdeteksi pada kelas *Thermal Overheating*.
3. **Uji-*t* standar berisiko menghasilkan signifikansi semu pada cross-validation.** Penggunaan uji-*t* konvensional pada perbandingan S2 ke S3 menghasilkan nilai p = 0,0037 (tampak signifikan); namun, setelah menerapkan koreksi Nadeau–Bengio untuk mengatasi ketergantungan antar-lipatan (*fold*), perbedaannya terbukti tidak signifikan secara statistik (p = 0,13).

**Missed detection (% gangguan terbaca Normal) dan false alarm, Logistic Regression**

| Kelas | S2 termal + listrik | S4 + akustik + sinyal |
|---|---|---|
| Mechanical Fault | **20,62** | 0,26 |
| Partial Discharge | 8,00 | 0,07 |
| Insulation Degradation | 0,33 | 0,40 |
| Arcing Fault / Thermal Overheating | 0,00 | 0,00 |
| **Semua gangguan** | **5,79** | **0,15** |
| False alarm (Normal → gangguan) | 27,56 | 0,86 |

**Deteksi anomali tanpa label (PCA dilatih hanya dengan data Normal), % alarm**

| Kelas | S2 SPE | S2 T² | S4 SPE | S4 T² |
|---|---|---|---|---|
| Arcing Fault | 3,84 | 91,14 | 4,76 | 100,00 |
| Insulation Degradation | 4,16 | 52,41 | 4,56 | 60,87 |
| Mechanical Fault | 2,51 | **5,16** | 4,63 | 77,53 |
| Partial Discharge | 2,51 | 15,14 | 4,16 | 93,06 |
| Thermal Overheating | 3,24 | 99,74 | 5,75 | 96,76 |
| **Semua gangguan** | 3,25 | 52,70 | 4,77 | **85,64** |
| False alarm (Normal uji) | 1,98 | 0,88 | 1,32 | 0,66 |

SPE (*reconstruction error*) hampir tidak menangkap gangguan. Gangguan pada data ini menggeser besar nilai di dalam pola korelasi normal, sehingga yang menangkapnya adalah Hotelling T². Dengan sensor termal saja, gangguan mekanis tetap tidak terlihat, baik oleh model *supervised* maupun *unsupervised*.

![Kinerja per skenario](result/skenario_f1.png)
![Missed detection](result/missed_detection.png)
![Learning curve](result/learning_curve_S2_S3.png)
![Deteksi anomali PCA](result/anomali_pca_S4.png)
![SHAP per kelas](result/shap_per_kelas_S4.png)

## 6. Implikasi untuk Manajemen Keselamatan Proses
- **Paket sensor menentukan jenis gangguan yang terlihat.** Keputusan investasi sensor (akustik/getaran) lebih berpengaruh daripada pilihan algoritma.
- ***Missed detection* adalah metrik keselamatan utama**, bukan akurasi. Gangguan yang terbaca Normal berarti elemen deteksi *barrier* gagal. Dengan sensor termal saja, 1 dari 5 gangguan mekanis lolos tanpa alarm.
- **Statistik pemantauan harus sesuai jenis penyimpangan.** Memakai SPE saja akan memberi rasa aman yang keliru; T² diperlukan untuk penyimpangan berupa pergeseran besar nilai.
- **Deteksi anomali tanpa label** sesuai dengan kondisi lapangan: data normal berlimpah, data gangguan langka.
- **Interpretabilitas (SHAP)** memungkinkan insinyur memeriksa apakah alasan model masuk akal secara fisis sebelum hasilnya dipercaya.

## 7. Keterbatasan
- Data publik kemungkinan **sintetis** (kelas seimbang sempurna, kolom *edge*/jaringan, kolom bernilai minimum tepat 0). Hasil **tidak boleh diklaim berlaku** untuk trafo di lapangan.
- Tegangan ±11 kV dan arus 126–302 A menunjukkan trafo kelas distribusi/daya kecil, bukan IBT 150/20 kV di Gardu Induk.
- Satu label per sampel; tidak ada dimensi waktu.
- Model termal disederhanakan (suhu belitan sebagai pendekatan titik panas; kertas diasumsikan *thermally upgraded*).

## 8. Struktur Repositori
```
transformer-fault-ml-psm/
├── README.md
├── requirements.txt
├── data/
│   └── Smart_Grid_Transformer_Fault_Dataset.csv   # salinan data Kaggle (CC0)
├── notebooks/
│   └── 01_transformer_fault_hybrid.ipynb  # notebook utama (Run all)
└── result/                                # tabel (.csv), gambar (.png), ringkasan_hasil.md
```

## 9. Cara Menjalankan
**Google Colab (disarankan):**
1. Klik tombol **Open in Colab** di bagian atas.
2. Pilih **Runtime → Run all**. Data dibaca otomatis dari folder `data/` repositori ini (cadangan: Kaggle). Tidak ada *path* lokal yang perlu diubah.
3. Waktu jalan ±30 menit pada CPU standar Colab (sel 5.1 dan 7.1 paling lama).
4. Hasil tersimpan di folder `result/` pada sesi Colab; sel terakhir dapat mengunduhnya sebagai `result.zip`.

**Lokal:**
```bash
git clone https://github.com/NataliaHS89/transformer-fault-ml-psm.git
cd transformer-fault-ml-psm
pip install -r requirements.txt
jupyter notebook notebooks/01_transformer_fault_hybrid.ipynb
```

## 10. Referensi
- Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. Dalam *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining* (hlm. 785–794). https://doi.org/10.1145/2939672.2939785
- IEEE. (2012). *IEEE guide for loading mineral-oil-immersed transformers and step-voltage regulators* (IEEE Std C57.91-2011). IEEE. (Telah digantikan oleh IEEE Std C57.91-2025; rumus F<sub>AA</sub> diambil dari edisi 2011.)
- International Electrotechnical Commission. (2018). *Power transformers – Part 7: Loading guide for mineral-oil-immersed power transformers* (IEC 60076-7:2018, Ed. 2.0). IEC.
- Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems, 30*, 4765–4774.
- MacGregor, J. F., & Kourti, T. (1995). Statistical process control of multivariate processes. *Control Engineering Practice, 3*(3), 403–414. https://doi.org/10.1016/0967-0661(95)00014-L
- Nadeau, C., & Bengio, Y. (2003). Inference for the generalization error. *Machine Learning, 52*(3), 239–281. https://doi.org/10.1023/A:1024068626366
- Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, É. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*(85), 2825–2830.
- programmer3. (t.t.). *Transformer fault dataset* [Data set]. Kaggle. https://www.kaggle.com/datasets/programmer3/transformer-fault-dataset

## Lisensi Data
Dataset: CC0 (domain publik), Kaggle `programmer3/transformer-fault-dataset`.
