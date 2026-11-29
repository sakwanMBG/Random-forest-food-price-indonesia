# Evaluasi Temporal dan Generalisasi Antarpasar Random Forest untuk Prediksi Kenaikan Signifikan Harga Pangan Bulanan di Indonesia

Repositori ini memuat dokumentasi eksperimen Random Forest untuk memprediksi kejadian kenaikan signifikan harga pangan satu bulan ke depan di Indonesia menggunakan dataset _Real-Time Food Prices_ (RTFP) dari World Bank. Penelitian berfokus pada evaluasi kinerja model klasifikasi, bukan pengembangan sistem peringatan dini yang siap digunakan.

## 1. Tujuan penelitian

- **RQ1 — Evaluasi temporal:** mengevaluasi kinerja Standard Random Forest dan Optimized Random Forest pada periode pengujian yang lebih baru.
- **RQ2 — Generalisasi antarpasar:** membandingkan kinerja Optimized Random Forest pada pasar latih dan pasar _holdout_.
- **RQ3 — Analisis kelompok:** mengevaluasi perbedaan kinerja berdasarkan komoditas dan tingkat kepercayaan data (`trust_score`).

## 2. Dataset

Sumber data: B. P. J. Andrée, _Monthly food price estimates by product and market_, World Bank, Development Data Group, 2021.

- Katalog dataset: [World Bank Microdata Library](https://doi.org/10.48529/2ZH0-JF55)
- Dokumentasi sumber, versi, dan ketentuan penggunaan: [data/README.md](data/README.md).
- Berkas yang digunakan: `IDN_RTFP_mkt_2007_2026-11-02.csv`
- Periode sumber: Januari 2007–November 2026.
- Bulan target terakhir untuk evaluasi: Oktober 2026. Bulan target November 2026 dikecualikan karena data bulan tersebut belum lengkap.
- Unit analisis: pasar–komoditas–bulan.
- Komoditas: beras, bawang merah, bawang putih, telur ayam, daging ayam, minyak goreng, dan gula.

| Karakteristik                                                |           Jumlah |
| ------------------------------------------------------------ | ---------------: |
| Observasi sumber (format wide)                               |           53.297 |
| Kolom sumber                                                 |               74 |
| Identitas pasar (`geo_id`)                                   |              223 |
| Observasi setelah transformasi long                          |          373.079 |
| Observasi setelah pelabelan, sebelum pembatasan bulan target |          343.420 |
| Observasi akhir                                              |          341.859 |
| Kelas negatif (0)                                            | 293.136 (85,75%) |
| Kelas positif (1)                                            |  48.723 (14,25%) |

**Catatan data:** jumlah 223 mengacu pada identitas `geo_id`, termasuk `gid_idn_national_average` (agregat nasional/Market Average), yang tidak merepresentasikan satu lokasi pasar individual. Agregat tersebut masih terdapat dalam implementasi eksperimen yang didokumentasikan. Berkas sumber harus sesuai dengan versi yang digunakan dalam penelitian; pembaruan dataset dapat menghasilkan jumlah observasi dan metrik yang berbeda. Distribusi ulang dataset mengikuti ketentuan akses dan lisensi World Bank.

## 3. Metodologi

### 3.1 Prapemrosesan dan pelabelan

1. Memilih 21 kolom sumber yang mencakup identitas, lokasi, waktu, harga komoditas, dan tingkat kepercayaan data.
2. Mentransformasikan kolom harga `c_*` dari format _wide_ ke _long_ menggunakan `melt`, kemudian menggabungkan nilai `trust_*` menjadi `trust_score`.
3. Memeriksa nilai kosong, duplikasi, harga tidak positif, dan kelengkapan urutan bulan.
4. Menghitung _simple return_ untuk interval 1, 3, dan 12 bulan.
5. Menentukan ambang historis persentil ke-90 (P90) untuk setiap pasangan pasar dan komoditas menggunakan _expanding window_ hingga bulan pengamatan, dengan minimal 18 perubahan harga valid.
6. Memberikan label 1 apabila perubahan harga aktual bulan berikutnya melampaui P90 historis, dan label 0 apabila tidak. Observasi tanpa riwayat yang memadai atau bulan target valid tidak disertakan.
7. Membentuk fitur musiman berupa sinus dan kosinus bulan pengamatan serta membatasi bulan target hingga Oktober 2026.

### 3.2 Fitur masukan

| Fitur        | Keterangan                            |
| ------------ | ------------------------------------- |
| `price`      | Harga pada bulan pengamatan           |
| `return_1m`  | Perubahan harga satu bulan            |
| `return_3m`  | Perubahan harga tiga bulan            |
| `return_12m` | Perubahan harga dua belas bulan       |
| `lat`        | Koordinat lintang                     |
| `lon`        | Koordinat bujur                       |
| `month_sin`  | Representasi sinus bulan pengamatan   |
| `month_cos`  | Representasi kosinus bulan pengamatan |
| `commodity`  | Jenis komoditas (kategorikal)         |

Sembilan fitur tersebut merupakan fitur sebelum _one-hot encoding_. Imputasi median untuk fitur numerik, imputasi modus untuk fitur kategorikal, serta _one-hot encoding_ diterapkan melalui `Pipeline` dan `ColumnTransformer`. Parameter prapemrosesan dipelajari dari data latih, termasuk di dalam setiap lipatan validasi silang.

`target` merupakan label klasifikasi. `target_return_1m` dan `threshold_p90` digunakan untuk pelabelan, sedangkan `trust_score` digunakan untuk pengelompokan evaluasi, bukan sebagai fitur masukan.

### 3.3 Pembagian data

Pembagian temporal dilakukan secara kronologis berdasarkan `target_month`. Pada skenario _spatial holdout_, identitas pasar dipisahkan dengan parameter `test_size=0.15` dan `random_state=42`, menghasilkan 189 identitas pasar latih dan 34 identitas pasar _holdout_.

| Data     | Periode bulan target    | Temporal | Pasar latih | Pasar holdout |
| -------- | ----------------------- | -------: | ----------: | ------------: |
| Latih    | Hingga Mei 2021         |  240.394 |     203.742 |             — |
| Validasi | Juni 2021–Februari 2024 |   51.513 |      43.659 |             — |
| Uji      | Maret 2024–Oktober 2026 |   49.952 |      42.336 |         7.616 |

Pasar _holdout_ tidak dilibatkan dalam pelatihan, validasi, atau optimasi hiperparameter. Riwayat harga pasar tersebut tetap digunakan untuk pembentukan fitur historisnya. Evaluasi bukan skenario _cold-start_ dan bukan pemisahan blok geografis.

### 3.4 Model dan optimasi

Standard Random Forest menggunakan 100 pohon keputusan dengan `random_state=42` dan parameter model lainnya mengikuti pengaturan bawaan pustaka. Optimasi dilakukan secara terpisah untuk skenario temporal dan _spatial holdout_ menggunakan `RandomizedSearchCV` dengan 20 kandidat, `TimeSeriesSplit` 3 fold berdasarkan bulan target unik, metrik `average_precision`, `random_state=42`, dan `refit=True`.

| Hiperparameter      | Ruang pencarian                    | Temporal terbaik | Spatial holdout terbaik |
| ------------------- | ---------------------------------- | ---------------- | ----------------------- |
| `n_estimators`      | 100, 200, 300, 400                 | 200              | 300                     |
| `max_depth`         | None, 10, 20, 30                   | 20               | None                    |
| `min_samples_split` | 2, 5, 10                           | 2                | 5                       |
| `min_samples_leaf`  | 1, 2, 4                            | 4                | 4                       |
| `max_features`      | sqrt, log2, None                   | sqrt             | sqrt                    |
| `class_weight`      | None, balanced, balanced_subsample | balanced         | balanced                |

Ambang klasifikasi dipilih dengan memaksimalkan F0.5 pada data validasi utama, bukan data uji. Skenario temporal menggunakan kandidat ambang dari `precision_recall_curve`, sedangkan skenario _spatial holdout_ menggunakan grid 0,05–0,95 dengan langkah 0,01.

| Model                          |      Ambang klasifikasi |
| ------------------------------ | ----------------------: |
| Standard RF — temporal         |                    0,30 |
| Optimized RF — temporal        | 0,450027 (sekitar 0,45) |
| Optimized RF — spatial holdout |                    0,43 |

### 3.5 Evaluasi

Metrik utama adalah Average Precision (AP), dengan precision, recall, F1-score, MCC, F0.5-score (pada evaluasi temporal), dan matriks konfusi sebagai metrik pendukung. Beberapa keluaran notebook menggunakan nama kolom `PR-AUC`, tetapi nilai tersebut dihitung menggunakan `average_precision_score` (AP), bukan integrasi trapezoidal kurva precision–recall.

Analisis komoditas dan `trust_score` menggunakan model hasil optimasi pada skenario _spatial holdout_. Pengelompokan tingkat kepercayaan menggunakan median `trust_score` data latih (9,0): rendah untuk skor < 9 dan tinggi untuk skor ≥ 9.

## 4. Ringkasan hasil eksperimen

Angka berikut merupakan hasil notebook untuk periode uji Maret 2024–Oktober 2026, dibulatkan menjadi empat angka desimal.

| Metrik     | Standard RF (temporal) | Optimized RF (temporal) | Pasar latih (spatial) | Pasar holdout (spatial) |
| ---------- | ---------------------: | ----------------------: | --------------------: | ----------------------: |
| AP         |                 0,2396 |                  0,2439 |                0,2411 |                  0,2583 |
| Precision  |                 0,2768 |                  0,2587 |                0,2526 |                  0,2723 |
| Recall     |                 0,2752 |                  0,2988 |                0,3137 |                  0,3273 |
| F1-score   |                 0,2760 |                  0,2773 |                0,2799 |                  0,2973 |
| MCC        |                 0,1550 |                  0,1463 |                0,1464 |                  0,1588 |
| F0.5-score |                 0,2765 |                  0,2658 |                     — |                       — |

Optimasi meningkatkan AP dan recall secara terbatas, tetapi tidak meningkatkan seluruh metrik. Pada pembagian _spatial holdout_ yang digunakan, kinerja pada pasar holdout tidak mengalami penurunan dibandingkan pasar latih. Kemampuan deteksi berbeda antarkomoditas, sedangkan hasil berdasarkan `trust_score` tidak menunjukkan pola yang konsisten pada seluruh metrik. Perbandingan antar-skenario tidak dimaksudkan sebagai pemeringkatan model pada rancangan evaluasi yang berbeda.

## 5. Struktur repositori

```text
random-forest-food-price-indonesia/
├── README.md
├── requirements.txt
├── data/
│   └── README.md
└── experiment/
    ├── random_forest.ipynb
    ├── IDN_RTFP_mkt_2007_2026-11-02.csv
    ├── gambar2_proporsi_kenaikan_signifikan_per_bulan.png
    ├── gambar3_perbandingan_ap_komoditas.png
    ├── pohon_random_forest.pdf
    └── pohon_random_forest.png
```

| Berkas                                                                                                                              | Keterangan                                                                                       |
| ----------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------ |
| [`requirements.txt`](requirements.txt)                                                                                              | Dependensi Python untuk eksperimen                                                               |
| [`data/README.md`](data/README.md)                                                                                                  | Dokumentasi sumber dan versi dataset                                                             |
| [`experiment/random_forest.ipynb`](experiment/random_forest.ipynb)                                                                  | Notebook pengolahan data, pelatihan, optimasi, evaluasi, dan visualisasi                         |
| `experiment/IDN_RTFP_mkt_2007_2026-11-02.csv`                                                                                       | Dataset sumber; simpan salinan lokal versi yang sama jika tidak didistribusikan dalam repositori |
| [`gambar2_proporsi_kenaikan_signifikan_per_bulan.png`](experiment/gambar2_proporsi_kenaikan_signifikan_per_bulan.png)               | Grafik proporsi kejadian positif per bulan target                                                |
| [`gambar3_perbandingan_ap_komoditas.png`](experiment/gambar3_perbandingan_ap_komoditas.png)                                         | Grafik perbandingan AP antarkomoditas pada pasar latih dan pasar holdout                         |
| [`pohon_random_forest.pdf`](experiment/pohon_random_forest.pdf) dan [`pohon_random_forest.png`](experiment/pohon_random_forest.png) | Visualisasi salah satu pohon keputusan dalam Random Forest                                       |

## 6. Cara menjalankan eksperimen

### 6.1 Lingkungan Python

Versi pustaka yang tercatat pada lingkungan penelitian:

| Pustaka      | Versi  |
| ------------ | ------ |
| pandas       | 3.0.5  |
| numpy        | 2.5.2  |
| matplotlib   | 3.11.1 |
| seaborn      | 0.13.2 |
| scikit-learn | 1.9.0  |
| ipython      | 9.16.1 |
| Python       | 3.14.7 |
| Jupyter      | 1.1.1  |

Unduh repositori melalui **Code → Download ZIP** pada GitHub atau klon melalui URL repositori. Buka terminal pada direktori utama repositori, kemudian jalankan:

```bash
python -m pip install -r requirements.txt
```

### 6.2 Menyiapkan dataset dan menjalankan notebook

1. Pastikan CSV `IDN_RTFP_mkt_2007_2026-11-02.csv` tersedia di folder `experiment/`. Jika tidak tersedia dalam repositori, lihat [dokumentasi dataset](data/README.md) untuk sumber dan versi yang diperlukan. Jangan mengganti versi data terbaru dengan sekadar mengubah nama berkasnya.
2. Jalankan Jupyter dari folder `experiment/` agar jalur relatif pembacaan CSV dan penyimpanan grafik sesuai dengan kode asli:

   ```bash
   cd experiment
   jupyter notebook random_forest.ipynb
   ```

3. Pilih kernel Python yang telah dipasangi dependensi dari `requirements.txt`.
4. Jalankan seluruh sel secara berurutan dari awal hingga akhir (_Restart Kernel and Run All Cells_).
5. Periksa jumlah observasi, nilai ambang klasifikasi, serta metrik hasil evaluasi. Notebook menyertakan pemeriksaan `assert` untuk mencocokkan hasil akhir dengan hasil eksperimen yang didokumentasikan.

Optimasi membutuhkan beberapa kali pelatihan model, sehingga kebutuhan waktu dan sumber daya komputasi bergantung pada perangkat serta lingkungan yang digunakan.

## 7. Visualisasi hasil

### 7.1 Proporsi kenaikan harga signifikan per bulan

![Proporsi kenaikan harga signifikan per bulan](experiment/gambar2_proporsi_kenaikan_signifikan_per_bulan.png)

Grafik memperlihatkan perubahan proporsi observasi kelas positif sepanjang periode bulan target yang digunakan.

### 7.2 Perbandingan AP antarkomoditas

![Perbandingan AP antarkomoditas](experiment/gambar3_perbandingan_ap_komoditas.png)

Grafik menunjukkan perbedaan kemampuan pemeringkatan kejadian positif berdasarkan komoditas pada pasar latih dan pasar holdout.

### 7.3 Visualisasi pohon keputusan

![Contoh pohon keputusan Random Forest](experiment/pohon_random_forest.png)

Visualisasi ini menampilkan contoh salah satu pohon keputusan, bukan keseluruhan ensemble Random Forest. Versi PDF tersedia [di sini](experiment/pohon_random_forest.pdf).

## 8. Keterbatasan

- Evaluasi _spatial holdout_ menggunakan satu pembagian acak identitas pasar; hasil belum mewakili seluruh kemungkinan pembagian atau kondisi geografis.
- Dataset mencakup agregat nasional. Pengaruh keberadaannya dan kelompok pemisahannya perlu diperhatikan saat menafsirkan generalisasi antarpasar; pengaruhnya belum diuji secara terpisah.
- Model menggunakan sembilan fitur masukan dan memiliki kemampuan deteksi yang masih terbatas; hasil tidak dimaksudkan sebagai sistem peringatan yang siap diterapkan.
- Kelompok `trust_score` tidak seimbang jumlah observasinya, sehingga perbedaan metrik perlu ditafsirkan dengan hati-hati.

## 9. Sitasi dan lisensi

Sumber dataset:

> B. P. J. Andrée, “Monthly food price estimates by product and market,” World Bank, Development Data Group, 2021. doi: 10.48529/2ZH0-JF55.

Informasi sitasi artikel dan DOI repositori dapat ditambahkan setelah tersedia. Lisensi kode belum ditetapkan; lisensi dataset mengikuti ketentuan penyedia data. Jangan mendistribusikan ulang dataset tanpa memastikan izin yang berlaku.
