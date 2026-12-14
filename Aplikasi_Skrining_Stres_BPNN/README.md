# Aplikasi Skrining Tingkat Stres Pelajar — BPNN Model 3b

Aplikasi web Streamlit untuk skrining awal tingkat stres pelajar berdasarkan 20 faktor
(`StressLevelDataset.csv`) menggunakan **Backpropagation Neural Network** arsitektur
**20–32–16–8–3**.

## Fitur tampilan
- **Tampilan modern**: font Poppins, navbar glass dengan logo & tautan aktif, hero dengan teks gradasi + kartu statistik, kartu hasil dengan *confidence ring*, batang grafik beranimasi, hover halus, dan palet yang menyesuaikan tema.
- **Gradasi warna dinamis** pada latar (animated gradient).
- **Navbar tetap di atas** dengan tautan: Beranda, Skrining, Model, Tentang.
- **Mode terang / gelap** cukup ikon (🌙/☀️) di kanan atas, tanpa tulisan.
- Widget native mengikuti tema ringan melalui `.streamlit/config.toml`; grafik dikelompokkan dalam panel yang bisa dibuka.
- Formulir 20 fitur dikelompokkan dalam **5 tab**: Psikologis, Fisiologis, Lingkungan, Akademik, Sosial.
- Kartu hasil berwarna (hijau / oranye / merah), grafik probabilitas, dan saran reflektif.
- **Probabilitas interaktif**: tiga tombol kelas (🟢/🟠/🔴) bisa diklik untuk membuka panel penjelasan: probabilitas saat ini, precision/recall/F1 per kelas (Tabel 4.11), saran, dan catatan bila kelas itu bukan prediksi terpilih.
- **Grafik dinamis (input → output)**: “Profil Input Anda” berubah langsung saat slider diganti, membandingkan nilai Anda dengan rata-rata dataset (garis penanda).
- **5 grafik ringkasan laporan**: distribusi target; perbandingan akurasi validasi silang vs data uji; metrik Model 3b; metrik per kelas; confusion matrix (199/220 benar). Grafik distribusi, metrik per kelas, dan confusion matrix menyorot kelas hasil prediksi terakhir.
- Kontras teks disesuaikan per tema (caption/keterangan lebih gelap di mode terang, lebih terang di mode gelap).
- Panel informasi model + disclaimer etis. Workflow pelatihan: `ipit.ows` (Orange3).

## Cara menjalankan
```bash
cd Aplikasi_Skrining_Stres_BPNN
pip install -r requirements.txt
streamlit run app.py
```
Browser akan membuka `http://localhost:8501`. Gunakan `streamlit run app.py --server.port 8502`
jika port 8501 sudah dipakai.

## Struktur berkas
| Berkas | Fungsi |
|---|---|
| `app.py` | Seluruh logika antarmuka dan prediksi |
| `model_3b.pkl` | Model BPNN terlatih (MLPClassifier, hidden 32–16–8, alpha 0,01, seed 42) |
| `scaler.pkl` | `MinMaxScaler` yang di-fit hanya pada 880 data latih (dari Yuza) |
| `feature_names.json` | Urutan 20 fitur sesuai dataset latih |
| `requirements.txt` | Dependensi Python |

## Alur input → proses → output
1. Pengguna mengisi 20 nilai integer dalam batas data dictionary.
2. Nilai disusun menjadi vektor `1×20` dengan **urutan identik** dengan data latih.
3. Vektor ditransformasi dengan `scaler.pkl` (**tanpa fitting ulang**, tanpa data leakage).
4. Model 3b menghasilkan probabilitas Softmax untuk kelas 0/1/2.
5. Aplikasi menampilkan kelas terprediksi, keyakinan, distribusi probabilitas, dan disclaimer.

## Pengujian (black-box)
| Kode | Skenario | Hasil diharapkan |
|---|---|---|
| UJI-01 | Input sampel kelas 0 | Prediksi Kelas 0 — Stres Rendah |
| UJI-02 | Input sampel kelas 1 | Prediksi Kelas 1 — Stres Sedang |
| UJI-03 | Input sampel kelas 2 | Prediksi Kelas 2 — Stres Tinggi + saran konsultasi |
| UJI-04 | Input kosong / di luar rentang (expander “Uji Validasi Input”) | Pesan peringatan, prediksi ditolak |
| UJI-05 | Toggle terang/gelap & gravity | Tampilan berubah langsung tanpa error |

## Catatan
- Hasil **bukan diagnosis**; hanya alat bantu skrining awal.
- Kelas 0 = Stres Rendah/Tidak Ada, 1 = Stres Sedang, 2 = Stres Tinggi (mengikuti Bab II laporan).
- Seluruh angka evaluasi berasal dari eksperimen kelompok, bukan perkiraan.
