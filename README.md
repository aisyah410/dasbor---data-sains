# Aplikasi skrining tingkat stres pelajar — BPNN Model 3b

Aplikasi web Streamlit untuk skrining awal tingkat stres pelajar berdasarkan 20 faktor
(`StressLevelDataset.csv`) menggunakan **Backpropagation Neural Network** arsitektur
**20–32–16–8–3**. Tampilan dibuat sebagai dashboard presentasi: rapi, lega, dan mudah
didemon-strasikan di depan kelas.

Repositori: https://github.com/aisyah410/dasbor---data-sains (branch `main`).
Silakan buat branch sendiri untuk revisi atau penambahan fitur.

## Fitur tampilan

- Tema profesional:sidebar gelap, area utama terang, tipografi Inter, kartu border, dan KPI ringkas.
- Hero card, tiga metrik ringkas (fitur, kelas, akurasi uji), dan panel ringkasan model di sidebar.
- Formulir 20 faktor dalam **lima kartu domain** (Psikologi, Fisiologi, Lingkungan, Akademik, Sosial).
- **Skenario cepat** di sidebar: muat contoh nilai kelas rendah/sedang/tinggi lalu klik *Jalankan skrining*.
- Kartu hasil berisi kelas, keyakinan model, grafik probabilitas tiga kelas, dan saran tindak lanjut.
- Tombol **Reset** mengembalikan seluruh input ke nilai awal.
- Panel **Spesifikasi model dan catatan metrik** serta disclaimer etis.
- Klik kelas hasil prediksi untuk melihat precision/recall/F1 per kelas dari laporan.
- Expander **Profil input** (nilai Anda vs rata-rata dataset) dan **Ringkasan eksperimen** (Tabel Bab IV).

## Cara menjalankan

```bash
cd Aplikasi_Skrining_Stres_BPNN
pip install -r requirements.txt
streamlit run app.py
```

Browser akan membuka `http://localhost:8501`. Gunakan `streamlit run app.py --server.port 8502`
jika port 8501 sudah dipakai. Tema dibaca dari `.streamlit/config.toml` saat server dimulai.

## Struktur berkas

| Berkas | Fungsi |
|---|---|
| `app.py` | Antarmuka dashboard dan alur prediksi |
| `app_versi_aisyah.py` | Cadangan kode aplikasi versi awal dari Aisyah |
| `model_3b.pkl` | Model BPNN terlatih (MLPClassifier, hidden 32–16–8, alpha 0,01, seed 42) |
| `scaler.pkl` | `MinMaxScaler` yang di-fit hanya pada 880 data latih (dari Yuza) |
| `feature_names.json` | Urutan 20 fitur sesuai dataset latih |
| `contoh_skenario.json` | Tiga baris contoh (satu per kelas) untuk tombol *Skenario cepat* |
| `statistik_dataset.json` | Rata-rata fitur dan angka eksperimen Bab IV (tanpa menyalin dataset) |
| `cek_app.py` | Cek otomatis tiga preset + tombol Reset (`python cek_app.py`) |
| `.streamlit/config.toml` | Tema warna, font, radius, dan toolbar |
| `requirements.txt` | Dependensi Python |
| `screenshots/` | Tangkapan layar untuk Bab IV.9 laporan |
| `Aplikasi_Skrining_Stres_BPNN/` | Versi aplikasi milik Aisyah (dibiarkan utuh sebagai bahan gabungan) |
| `kumpulan_tugas/` | Dokumen, kode EDA/preprocessing, workflow Orange, dan dataset untuk pengumpulan |

## Alur input → proses → output

1. Pengguna mengisi 20 nilai integer dalam batas data dictionary (widget membatasi rentang).
2. Nilai disusun menjadi vektor `1×20` dengan **urutan identik** dengan data latih.
3. Vektor ditransformasi dengan `scaler.pkl` (**tanpa fitting ulang**, tanpa data leakage).
   Formulir menerima nilai asli, jadi normalisasi dilakukan tepat sekali sebelum prediksi.
4. Model 3b menghasilkan probabilitas Softmax untuk kelas 0/1/2.
5. Aplikasi menampilkan kelas terprediksi, keyakinan, grafik probabilitas, saran, dan disclaimer.

## Pengujian (black-box)

| Kode | Skenario | Hasil diharapkan |
|---|---|---|
| UJI-01 | Skenario cepat → Rendah → Muat → Jalankan skrining | Kelas 0 — Stres rendah / tidak ada |
| UJI-02 | Skenario cepat → Sedang → Muat → Jalankan skrining | Kelas 1 — Stres sedang |
| UJI-03 | Skenario cepat → Tinggi → Muat → Jalankan skrining | Kelas 2 — Stres tinggi + saran konsultasi |
| UJI-04 | Tombol Reset setelah prediksi | Input kembali ke nilai awal, hasil hilang |
| UJI-05 | Buka panel *Spesifikasi model* | Tabel konfigurasi dan metrik tampil tanpa error |

## Screenshot untuk laporan

Folder `screenshots/` berisi delapan tangkapan layar versi gabungan (tampilan awal,
formulir, hasil ketiga kelas, profil input, ringkasan eksperimen, dan spesifikasi model).
Daftar dan saran caption ada di `screenshots/daftar_screenshot.md`.

## Kumpulan tugas

Folder `kumpulan_tugas/` berisi satu tempat untuk bahan pengumpulan:

- `dokumen/`: `LAPORAN DATA SAINS.docx`, `laporan_data_understanding.docx`,
  `laporan_eda.docx`, `laporan_preprocessing.docx`, dan `TUGAS PROJECT 3.pdf`.
- `kode/`: `eda_analysis.py`, `preprocessing.py`, dan workflow Orange `ipit.ows`.
- `data/`: `StressLevelDataset.csv` (salinan; dataset asli tidak diubah).

Catatan: laporan utama masih dalam revisi Aisyah, jadi salinan di sini adalah versi
pada saat pengumpulan dibuat.

## Catatan

- Hasil **bukan diagnosis**; hanya alat bantu skrining awal.
- Kelas 0 = Stres rendah/tidak ada, 1 = Stres sedang, 2 = Stres tinggi (mengikuti Bab II laporan).
- Akurasi uji artefak `model_3b.pkl` yang dipakai aplikasi = **89,1%** (F1 macro 0,891).
  Angka 90,5% di laporan berasal dari eksperimen Orange; keduanya dibedakan di panel informasi.
- `dataset_train.csv` dan `dataset_test.csv` **sudah ternormalisasi** [0, 1]; jangan ditransformasi
  ulang dengan `scaler.pkl` saat mengevaluasi (double scaling menurunkan akurasi menjadi ±34%).
  Formulir aplikasi menerima nilai asli sehingga tetap harus melewati `scaler.pkl` sekali.
