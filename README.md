# Evaluasi Temporal dan Generalisasi Antarpasar Random Forest untuk Prediksi Kenaikan Signifikan Harga Pangan Bulanan di Indonesia

Repositori ini memuat dokumentasi eksperimen Random Forest untuk memprediksi kejadian kenaikan signifikan harga pangan satu bulan ke depan di Indonesia menggunakan dataset *Real-Time Food Prices* (RTFP) dari World Bank. Penelitian berfokus pada evaluasi kinerja model klasifikasi, bukan pengembangan sistem peringatan dini yang siap digunakan.

## 1. Tujuan penelitian

- **RQ1 — Evaluasi temporal:** mengevaluasi kinerja Standard Random Forest dan Optimized Random Forest pada periode pengujian yang lebih baru.
- **RQ2 — Generalisasi antarpasar:** membandingkan kinerja Optimized Random Forest pada pasar latih dan pasar *holdout*.
- **RQ3 — Analisis kelompok:** mengevaluasi perbedaan kinerja berdasarkan komoditas dan tingkat kepercayaan data (`trust_score`).

## 2. Dataset

Sumber data: B. P. J. Andrée, *Monthly food price estimates by product and market*, World Bank, Development Data Group, 2021.

- Katalog dataset: https://doi.org/10.48529/2ZH0-JF55
- Berkas yang digunakan: `IDN_RTFP_mkt_2007_2026-11-02.csv`
- Periode sumber: Januari 2007–November 2026.
- Bulan target terakhir untuk evaluasi: Oktober 2026. Bulan target November 2026 dikecualikan karena data bulan tersebut belum lengkap.
- Unit analisis: pasar–komoditas–bulan.
- Komoditas: beras, bawang merah, bawang putih, telur ayam, daging ayam, minyak goreng, dan gula.

| Karakteristik | Jumlah |
|---|---:|
| Observasi sumber (format wide) | 53.297 |
| Kolom sumber | 74 |
| Identitas pasar (`geo_id`) | 223 |
| Observasi setelah transformasi long | 373.079 |
| Observasi setelah pelabelan, sebelum pembatasan bulan target | 343.420 |
| Observasi akhir | 341.859 |
| Kelas negatif (0) | 293.136 (85,75%) |
| Kelas positif (1) | 48.723 (14,25%) |

**Catatan data:** jumlah 223 mengacu pada identitas `geo_id`, termasuk `gid_idn_national_average` (agregat nasional/Market Average), yang tidak merepresentasikan satu lokasi pasar individual. Agregat tersebut masih terdapat dalam implementasi eksperimen yang didokumentasikan. Berkas sumber harus sesuai dengan versi yang digunakan dalam penelitian; pembaruan dataset dapat menghasilkan jumlah observasi dan metrik yang berbeda. Distribusi ulang dataset mengikuti ketentuan akses dan lisensi World Bank.

## 3. Metodologi

### 3.1 Prapemrosesan dan pelabelan

1. Memilih 21 kolom sumber yang mencakup identitas, lokasi, waktu, harga komoditas, dan tingkat kepercayaan data.
2. Mentransformasikan kolom harga `c_*` dari format *wide* ke *long* menggunakan `melt`, kemudian menggabungkan nilai `trust_*` menjadi `trust_score`.
3. Memeriksa nilai kosong, duplikasi, harga tidak positif, dan kelengkapan urutan bulan.
4. Menghitung *simple return* untuk interval 1, 3, dan 12 bulan.
5. Menentukan ambang historis persentil ke-90 (P90) untuk setiap pasangan pasar dan komoditas menggunakan *expanding window* hingga bulan pengamatan, dengan minimal 18 perubahan harga valid.
6. Memberikan label 1 apabila perubahan harga aktual bulan berikutnya melampaui P90 historis, dan label 0 apabila tidak. Observasi tanpa riwayat yang memadai atau bulan target valid tidak disertakan.
7. Membentuk fitur musiman berupa sinus dan kosinus bulan pengamatan serta membatasi bulan target hingga Oktober 2026.

### 3.2 Fitur masukan

| Fitur | Keterangan |
|---|---|
| `price` | Harga pada bulan pengamatan |
| `return_1m` | Perubahan harga satu bulan |
| `return_3m` | Perubahan harga tiga bulan |
| `return_12m` | Perubahan harga dua belas bulan |
| `lat` | Koordinat lintang |
| `lon` | Koordinat bujur |
| `month_sin` | Representasi sinus bulan pengamatan |
| `month_cos` | Representasi kosinus bulan pengamatan |
| `commodity` | Jenis komoditas (kategorikal) |

Sembilan fitur tersebut merupakan fitur sebelum *one-hot encoding*. Imputasi median untuk fitur numerik, imputasi modus untuk fitur kategorikal, serta *one-hot encoding* diterapkan melalui `Pipeline` dan `ColumnTransformer`. Parameter prapemrosesan dipelajari dari data latih, termasuk di dalam setiap lipatan validasi silang.

`target` merupakan label klasifikasi. `target_return_1m` dan `threshold_p90` digunakan untuk pelabelan, sedangkan `trust_score` digunakan untuk pengelompokan evaluasi, bukan sebagai fitur masukan.

### 3.3 Pembagian data

Pembagian temporal dilakukan secara kronologis berdasarkan `target_month`. Pada skenario *spatial holdout*, identitas pasar dipisahkan dengan parameter `test_size=0.15` dan `random_state=42`, menghasilkan 189 identitas pasar latih dan 34 identitas pasar *holdout*.

| Data | Periode bulan target | Temporal | Pasar latih | Pasar holdout |
|---|---|---:|---:|---:|
| Latih | Hingga Mei 2021 | 240.394 | 203.742 | — |
| Validasi | Juni 2021–Februari 2024 | 51.513 | 43.659 | — |
| Uji | Maret 2024–Oktober 2026 | 49.952 | 42.336 | 7.616 |

Pasar *holdout* tidak dilibatkan dalam pelatihan, validasi, atau optimasi hiperparameter. Riwayat harga pasar tersebut tetap digunakan untuk pembentukan fitur historisnya. Evaluasi bukan skenario *cold-start* dan bukan pemisahan blok geografis.

### 3.4 Model dan optimasi

Standard Random Forest menggunakan 100 pohon keputusan dengan `random_state=42` dan parameter model lainnya mengikuti pengaturan bawaan pustaka. Optimasi dilakukan secara terpisah untuk skenario temporal dan *spatial holdout* menggunakan `RandomizedSearchCV` dengan 20 kandidat, `TimeSeriesSplit` 3 fold berdasarkan bulan target unik, metrik `average_precision`, `random_state=42`, dan `refit=True`.

| Hiperparameter | Ruang pencarian | Temporal terbaik | Spatial holdout terbaik |
|---|---|---|---|
| `n_estimators` | 100, 200, 300, 400 | 200 | 300 |
| `max_depth` | None, 10, 20, 30 | 20 | None |
| `min_samples_split` | 2, 5, 10 | 2 | 5 |
| `min_samples_leaf` | 1, 2, 4 | 4 | 4 |
| `max_features` | sqrt, log2, None | sqrt | sqrt |
| `class_weight` | None, balanced, balanced_subsample | balanced | balanced |

Ambang klasifikasi dipilih dengan memaksimalkan F0.5 pada data validasi utama, bukan data uji. Skenario temporal menggunakan kandidat ambang dari `precision_recall_curve`, sedangkan skenario *spatial holdout* menggunakan grid 0,05–0,95 dengan langkah 0,01.

| Model | Ambang klasifikasi |
|---|---:|
| Standard RF — temporal | 0,30 |
| Optimized RF — temporal | 0,450027 (sekitar 0,45) |
| Optimized RF — spatial holdout | 0,43 |

### 3.5 Evaluasi

Metrik utama adalah Average Precision (AP), dengan precision, recall, F1-score, MCC, F0.5-score (pada evaluasi temporal), dan matriks konfusi sebagai metrik pendukung. Beberapa keluaran notebook menggunakan nama kolom `PR-AUC`, tetapi nilai tersebut dihitung menggunakan `average_precision_score` (AP), bukan integrasi trapezoidal kurva precision–recall.

Analisis komoditas dan `trust_score` menggunakan model hasil optimasi pada skenario *spatial holdout*. Pengelompokan tingkat kepercayaan menggunakan median `trust_score` data latih (9,0): rendah untuk skor < 9 dan tinggi untuk skor ≥ 9.

## 4. Ringkasan hasil eksperimen

Angka berikut merupakan hasil notebook untuk periode uji Maret 2024–Oktober 2026, dibulatkan menjadi empat angka desimal.

| Metrik | Standard RF (temporal) | Optimized RF (temporal) | Pasar latih (spatial) | Pasar holdout (spatial) |
|---|---:|---:|---:|---:|
| AP | 0,2396 | 0,2439 | 0,2411 | 0,2583 |
| Precision | 0,2768 | 0,2587 | 0,2526 | 0,2723 |
| Recall | 0,2752 | 0,2988 | 0,3137 | 0,3273 |
| F1-score | 0,2760 | 0,2773 | 0,2799 | 0,2973 |
| MCC | 0,1550 | 0,1463 | 0,1464 | 0,1588 |
| F0.5-score | 0,2765 | 0,2658 | — | — |

Optimasi meningkatkan AP dan recall secara terbatas, tetapi tidak meningkatkan seluruh metrik. Pada pembagian *spatial holdout* yang digunakan, kinerja pada pasar holdout tidak mengalami penurunan dibandingkan pasar latih. Kemampuan deteksi berbeda antarkomoditas, sedangkan hasil berdasarkan `trust_score` tidak menunjukkan pola yang konsisten pada seluruh metrik. Perbandingan antar-skenario tidak dimaksudkan sebagai pemeringkatan model pada rancangan evaluasi yang berbeda.

## 5. Struktur repositori yang disarankan

```text
.
├── README.md
├── notebook.ipynb
├── requirements.txt
├── IDN_RTFP_mkt_2007_2026-11-02.csv  # salinan lokal, jika akses/lisensi mengizinkan
├── results/                        # opsional: ekspor tabel evaluasi
└── figures/                        # opsional: grafik hasil penelitian
```

Gunakan nama `notebook.ipynb` untuk notebook asli yang dapat dijalankan, atau sesuaikan nama tersebut dengan berkas sebenarnya. Struktur ini adalah target penataan; berkas dan direktori opsional perlu ditambahkan sebelum dinyatakan tersedia di repositori.

## 6. Cara menjalankan eksperimen

### 6.1 Lingkungan Python

Pustaka utama yang digunakan: `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, dan `ipython`. Jupyter diperlukan untuk menjalankan notebook secara interaktif.

Gunakan versi Python dan pustaka yang sama dengan lingkungan eksperimen asli. Versi persis belum dicatat dalam dokumentasi ini. Buat `requirements.txt` dari lingkungan asli (sebaiknya lingkungan khusus penelitian) dengan perintah:

```bash
python -m pip freeze > requirements.txt
```

Setelah berkas tersebut tersedia, pasang dependensi di lingkungan baru:

```bash
python -m pip install -r requirements.txt
```

Jika belum tersedia, pemasangan awal berikut dapat digunakan untuk menyiapkan lingkungan, tetapi belum menjamin reproduksi angka yang identik:

```bash
python -m pip install pandas numpy matplotlib seaborn scikit-learn ipython notebook
```

### 6.2 Menjalankan notebook

1. Unduh atau klon repositori ke komputer lokal.
2. Siapkan dataset dengan versi dan nama berkas seperti tercantum pada Bagian 2. Tempatkan CSV di direktori kerja notebook sesuai pemanggilan `pd.read_csv` dalam kode.
3. Buka notebook asli yang telah diunggah melalui Jupyter Notebook:

   ```bash
   jupyter notebook notebook.ipynb
   ```

4. Jalankan seluruh sel secara berurutan dari awal hingga akhir (*Restart Kernel and Run All Cells*).
5. Periksa jumlah observasi, nilai ambang klasifikasi, dan metrik terhadap Bagian 2–4. Notebook memuat pemeriksaan `assert` untuk memvalidasi hasil akhir.

Optimasi membutuhkan beberapa kali pelatihan model, sehingga waktu dan kebutuhan sumber daya komputasi bergantung pada perangkat serta lingkungan yang digunakan.

## 7. Keterbatasan

- Evaluasi *spatial holdout* menggunakan satu pembagian acak identitas pasar; hasil belum mewakili seluruh kemungkinan pembagian atau kondisi geografis.
- Dataset mencakup agregat nasional. Pengaruh keberadaannya dan kelompok pemisahannya perlu diperhatikan saat menafsirkan generalisasi antarpasar; pengaruhnya belum diuji secara terpisah.
- Model menggunakan sembilan fitur masukan dan memiliki kemampuan deteksi yang masih terbatas; hasil tidak dimaksudkan sebagai sistem peringatan yang siap diterapkan.
- Kelompok `trust_score` tidak seimbang jumlah observasinya, sehingga perbedaan metrik perlu ditafsirkan dengan hati-hati.

## 8. Sitasi dan lisensi

Sumber dataset:

> B. P. J. Andrée, “Monthly food price estimates by product and market,” World Bank, Development Data Group, 2021. doi: 10.48529/2ZH0-JF55.

Informasi sitasi artikel dan DOI repositori dapat ditambahkan setelah tersedia. Lisensi kode belum ditetapkan; lisensi dataset mengikuti ketentuan penyedia data. Jangan mendistribusikan ulang dataset tanpa memastikan izin yang berlaku.
