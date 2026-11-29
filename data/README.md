# Dataset

Penelitian ini menggunakan dataset Indonesia Real-Time Food Prices (RTFP) dari World Bank Microdata Library.

## Sumber data

- Judul dataset: Monthly food price estimates by product and market — Indonesia
- Produsen: Bo Pieter Johannes Andrée
- Penerbit: World Bank Microdata Library
- Reference ID: `IDN_2021_RTFP_v02_M`
- DOI: https://doi.org/10.48529/2ZH0-JF55
- Katalog: https://microdata.worldbank.org/catalog/6166
- Halaman unduhan: https://microdata.worldbank.org/catalog/6166/get-microdata
- Versi yang digunakan: 2026-11-02
- Nama file: `IDN_RTFP_mkt_2007_2026-11-02.csv`
- Periode data sumber: Januari 2007–November 2026
- Ukuran data sumber: 53.297 observasi dan 74 variabel

## Cakupan penelitian

Tujuh komoditas yang digunakan adalah beras, bawang merah, bawang putih, telur, daging ayam, minyak goreng, dan gula. Unit analisis setelah transformasi data adalah pasar–komoditas–bulan.

Penelitian menggunakan estimasi harga pada kolom `c_*` dan skor kepercayaan pada kolom `trust_*` untuk ketujuh komoditas tersebut. Setelah rekayasa fitur, pelabelan, dan pengeluaran observasi dengan bulan target November 2026, diperoleh 341.859 observasi berlabel untuk pemodelan dan evaluasi. Bulan target terakhir yang digunakan adalah Oktober 2026.

## Cara memperoleh dan menggunakan dataset

1. Buka halaman unduhan World Bank di atas.
2. Gunakan salinan dataset versi 2026-11-02 yang sama dengan eksperimen asli. Katalog World Bank diperbarui secara berkala; versi yang tersedia saat ini mungkin berbeda. Ketersediaan unduhan versi lama belum terverifikasi.
3. Simpan file CSV asli pada direktori kerja notebook (misalnya direktori utama repositori), sesuai dengan kode `pd.read_csv('IDN_RTFP_mkt_2007_2026-11-02.csv')`. Jika file disimpan di folder `data/`, sesuaikan jalur pembacaan menjadi `data/IDN_RTFP_mkt_2007_2026-11-02.csv`.
4. Instal dependensi dari `requirements.txt`, lalu jalankan notebook secara berurutan.

Jangan sekadar mengganti nama file dari versi terbaru menjadi nama versi asli. Perbedaan versi data dapat menghasilkan hasil eksperimen yang berbeda, meskipun jumlah baris dan kolom sama.

## Sitasi dataset

Andrée, B. P. J. (2021). *Monthly food price estimates by product and market: Indonesia* (Version 2026-11-02) [Data set]. World Bank Microdata Library. https://doi.org/10.48529/2ZH0-JF55

## Ketentuan penggunaan

Pengguna data harus mengikuti ketentuan akses dan penggunaan yang tercantum pada katalog resmi World Bank. Dokumentasi ini tidak mendistribusikan ulang file CSV dan tidak menyiratkan dukungan World Bank terhadap penelitian ini.
