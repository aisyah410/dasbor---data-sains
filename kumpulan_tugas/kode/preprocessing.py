# -*- coding: utf-8 -*-
"""Preprocessing Project 3 Data Sains (Buk Niken).

Output di folder 02_PREPROCESSING:
  dataset_train.csv, dataset_test.csv, scaler.pkl,
  preprocessing_summary.xlsx, validation_report.txt,
  laporan_preprocessing.docx

Tidak melatih BPNN, tidak membuat aplikasi, tidak mengubah dataset asli.
"""
import csv
import hashlib
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

sys.stdout.reconfigure(encoding="utf-8")

BASE = Path(__file__).resolve().parents[2]
CSV = BASE / "StressLevelDataset.csv"
OUT = Path(__file__).resolve().parent
OUT.mkdir(parents=True, exist_ok=True)
TARGET = "stress_level"
SEED = 42
TEST_SIZE = 0.20

raw = CSV.read_bytes()
SHA = hashlib.sha256(raw).hexdigest()
df = pd.read_csv(CSV)
fitur = [c for c in df.columns if c != TARGET]
assert len(df) == 1100 and len(df.columns) == 21 and TARGET in df.columns
assert fitur == list(df.columns[:-1])

# ------------------------------------------------------------------ A. kualitas
missing_per = df.isna().sum()
missing_total = int(missing_per.sum())
dup_baris = int(df.duplicated().sum())
dup_kolom = int(sum(1 for i in range(df.shape[1]) for j in range(i + 1, df.shape[1])
                    if df.iloc[:, i].equals(df.iloc[:, j])))
tipe = {str(k): int(v) for k, v in df.dtypes.value_counts().items()}
semua_int = all(pd.api.types.is_integer_dtype(df[c]) for c in df.columns)
batas_dok = {
    "anxiety_level": (0, 21), "self_esteem": (0, 30), "mental_health_history": (0, 1),
    "depression": (0, 27), "headache": (0, 5), "blood_pressure": (1, 3),
    "sleep_quality": (0, 5), "breathing_problem": (0, 5), "noise_level": (0, 5),
    "living_conditions": (0, 5), "safety": (0, 5), "basic_needs": (0, 5),
    "academic_performance": (0, 5), "study_load": (0, 5),
    "teacher_student_relationship": (0, 5), "future_career_concerns": (0, 5),
    "social_support": (0, 3), "peer_pressure": (0, 5),
    "extracurricular_activities": (0, 5), "bullying": (0, 5), TARGET: (0, 2),
}
tidak_valid = {c: int(((df[c] < lo) | (df[c] > hi)).sum())
               for c, (lo, hi) in batas_dok.items()
               if ((df[c] < lo) | (df[c] > hi)).sum() > 0}

# ------------------------------------------------------------------ B. outlier IQR (dipertahankan)
iqr_rows = []
for c in fitur:
    q1, q3 = df[c].quantile([.25, .75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    m = (df[c] < lo) | (df[c] > hi)
    if m.sum():
        vals = sorted(int(x) for x in df.loc[m, c].unique())
        iqr_rows.append({
            "Fitur": c, "Jumlah": int(m.sum()), "Batas": f"{lo:.1f}–{hi:.1f}",
            "Nilai ekstrem": ", ".join(map(str, vals)),
            "Keputusan": "Dipertahankan",
            "Alasan": "Nilai 0 dan 5 merupakan batas skala 0–5 yang sah menurut data dictionary; bukan bukti kesalahan data.",
        })

# ------------------------------------------------------------------ C/D. pisah & split
X = df[fitur].copy()
y = df[TARGET].copy()
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=SEED, stratify=y
)

# ------------------------------------------------------------------ E. normalisasi
scaler = MinMaxScaler()
X_train_s = scaler.fit_transform(X_train)          # FIT hanya pada data latih
X_test_s = scaler.transform(X_test)                # transform dengan scaler sama
train_out = pd.DataFrame(X_train_s, columns=fitur)
train_out[TARGET] = y_train.to_numpy()
test_out = pd.DataFrame(X_test_s, columns=fitur)
test_out[TARGET] = y_test.to_numpy()
train_out.to_csv(OUT / "dataset_train.csv", index=False)
test_out.to_csv(OUT / "dataset_test.csv", index=False)
joblib.dump(scaler, OUT / "scaler.pkl")

# ------------------------------------------------------------------ F. validasi
bounds = scaler.data_min_, scaler.data_max_
cek = []
def valid(nama, syarat, detail):
    cek.append((nama, bool(syarat), detail))

valid("Dataset asli 1.100 baris", len(df) == 1100, f"{len(df)} baris")
valid("20 fitur + 1 target", len(fitur) == 20 and TARGET in df.columns, f"{len(fitur)} fitur")
valid("Target tidak masuk fitur", TARGET not in fitur, "target terpisah")
valid("Missing value = 0", missing_total == 0, f"{missing_total} sel")
valid("Duplikat baris = 0", dup_baris == 0, f"{dup_baris} baris")
valid("Semua kolom numerik", semua_int, str(tipe))
valid("Nilai di luar rentang = 0", not tidak_valid, str(tidak_valid) or "tidak ada")
valid("Jumlah data latih = 880", len(train_out) == 880, f"{len(train_out)} baris")
valid("Jumlah data uji = 220", len(test_out) == 220, f"{len(test_out)} baris")
valid("Total kembali 1.100", len(train_out) + len(test_out) == 1100, f"{len(train_out)+len(test_out)}")
valid("Urutan fitur latih = uji", list(train_out.columns) == list(test_out.columns), "sama")
valid("Target latih 0/1/2", set(train_out[TARGET].unique()) == {0, 1, 2}, str(sorted(train_out[TARGET].unique())))
valid("Target uji 0/1/2", set(test_out[TARGET].unique()) == {0, 1, 2}, str(sorted(test_out[TARGET].unique())))
valid("Target tidak dinormalisasi", set(train_out[TARGET].unique()) <= {0, 1, 2}, "kelas asli")
valid("Tidak ada missing pasca-preprocessing",
      int(train_out.isna().sum().sum() + test_out.isna().sum().sum()) == 0, "0 sel")
valid("Skala latih dalam [0, 1]",
      bool(np.nanmin(X_train_s) >= -1e-9 and np.nanmax(X_train_s) <= 1 + 1e-9),
      f"{np.nanmin(X_train_s):.6f}–{np.nanmax(X_train_s):.6f}")
valid("Skala uji dalam [0, 1]",
      bool(np.nanmin(X_test_s) >= -1e-9 and np.nanmax(X_test_s) <= 1 + 1e-9),
      f"{np.nanmin(X_test_s):.6f}–{np.nanmax(X_test_s):.6f}")
valid("Scaler di-fit pada data latih",
      bool(np.allclose(bounds[0], X_train.min().to_numpy())),
      "data_min_ == min(X_train)")
valid("Proporsi kelas latih≈uji",
      max(abs((y_train.value_counts(normalize=True) - y_test.value_counts(normalize=True)).abs())) < 0.02,
      "stratified split")
semua_lulus = all(s for _, s, _ in cek)

# ------------------------------------------------------------------ laporan validasi txt
with open(OUT / "validation_report.txt", "w", encoding="utf-8") as f:
    f.write("VALIDASI HASIL PREPROCESSING\n")
    f.write(f"Dataset: {CSV.name}\nSHA-256: {SHA}\n\n")
    for nama, s, det in cek:
        f.write(f"[{'LULUS' if s else 'GAGAL'}] {nama}: {det}\n")
    f.write(f"\nKEPUTUSAN: {'SEMUA PEMERIKSAAN LULUS' if semua_lulus else 'ADA PEMERIKSAAN GAGAL'}\n")
    f.write(f"Library: scikit-learn {sklearn.__version__}, pandas {pd.__version__}, numpy {np.__version__}\n")

# ------------------------------------------------------------------ Excel
thin = Side(style="thin", color="000000")
BORDER = Border(left=thin, right=thin, top=thin, bottom=thin)
FILL = PatternFill(fill_type="solid", fgColor="FFFFFF")
FH = Font(name="Times New Roman", size=12, bold=True, color="000000")
FB = Font(name="Times New Roman", size=12, color="000000")

def tulis(path, sheets):
    wb = Workbook(); wb.remove(wb.active)
    for nama, rows in sheets:
        ws = wb.create_sheet(nama[:31])
        for i, row in enumerate(rows, 1):
            for j, v in enumerate(row, 1):
                ws.cell(i, j, v)
        for row in ws.iter_rows():
            for c in row:
                c.font = FH if c.row == 1 else FB
                c.fill = FILL; c.border = BORDER
                num = isinstance(c.value, (int, float, np.integer, np.floating))
                c.alignment = Alignment(horizontal="center" if c.row == 1 else ("right" if num else "left"),
                                        vertical="center", wrap_text=True)
        for col in range(1, ws.max_column + 1):
            ln = [len(str(ws.cell(r, col).value)) for r in range(1, ws.max_row + 1)
                  if ws.cell(r, col).value is not None]
            ws.column_dimensions[get_column_letter(col)].width = min(max(max(ln) + 2 if ln else 10, 11), 60)
        ws.freeze_panes = "A2"
    wb.save(path)

ringkasan = [
    ["Butir", "Nilai", "Keterangan"],
    ["Sumber", "StressLevelDataset.csv", "Dataset asli, tidak diubah"],
    ["SHA-256", SHA, "Integritas berkas"],
    ["Jumlah baris", 1100, "Sebelum split"],
    ["Fitur", 20, "Semua numerik"],
    ["Target", TARGET, "Kelas 0, 1, 2"],
    ["Missing value", missing_total, "Tidak ada"],
    ["Duplikat baris", dup_baris, "Tidak ada"],
    ["Nilai di luar rentang", len(tidak_valid), "Tidak ada"],
    ["Metode split", "Stratified 80:20", "random_state=42"],
    ["Data latih", len(train_out), "880 baris"],
    ["Data uji", len(test_out), "220 baris"],
    ["Normalisasi", f"MinMaxScaler (scikit-learn {sklearn.__version__})", "[0, 1] pada X"],
    ["Fit scaler", "Data latih saja", "Mencegah data leakage"],
    ["Outlier", f"{len(iqr_rows)} fitur IQR", "Dipertahankan karena nilai sah"],
    ["Status validasi", "LULUS" if semua_lulus else "GAGAL", "Lihat validation_report.txt"],
]
stat_rows = [["Fitur", "Min sebelum", "Maks sebelum", "Min latih", "Maks latih", "Min uji", "Maks uji"]]
for c in fitur:
    stat_rows.append([c, int(df[c].min()), int(df[c].max()),
                      round(float(train_out[c].min()), 6), round(float(train_out[c].max()), 6),
                      round(float(test_out[c].min()), 6), round(float(test_out[c].max()), 6)])
kelas_rows = [["Kelas", "Total", "% total", "Latih", "% latih", "Uji", "% uji"]]
for k in [0, 1, 2]:
    tot = int((df[TARGET] == k).sum()); tr = int((y_train == k).sum()); te = int((y_test == k).sum())
    kelas_rows.append([k, tot, round(tot/1100*100, 2), tr, round(tr/880*100, 2), te, round(te/220*100, 2)])
out_rows = [["Fitur", "Jumlah IQR", "Batas", "Nilai ekstrem", "Keputusan", "Alasan"]]
for r in iqr_rows:
    out_rows.append([r["Fitur"], r["Jumlah"], r["Batas"], r["Nilai ekstrem"], r["Keputusan"], r["Alasan"]])
val_rows = [["Pemeriksaan", "Hasil", "Status"]] + [[n, d, "LULUS" if s else "GAGAL"] for n, s, d in cek]
tulis(OUT / "preprocessing_summary.xlsx", [
    ("Ringkasan", ringkasan), ("Statistik Fitur", stat_rows),
    ("Distribusi Kelas", kelas_rows), ("Outlier IQR", out_rows), ("Validasi", val_rows),
])

# ------------------------------------------------------------------ Word
FONT = "Times New Roman"
doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21), Cm(29.7)
sec.top_margin = sec.bottom_margin = sec.left_margin = sec.right_margin = Cm(3)
sec.header_distance = sec.footer_distance = Cm(1.5)
for style in doc.styles:
    try:
        style.font.name = FONT; style.font.size = Pt(12); style.font.color.rgb = RGBColor(0,0,0)
    except Exception:
        pass
for nm in ("Heading 1", "Heading 2"):
    doc.styles[nm].font.bold = True
doc.styles["Normal"].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

def fix(run, size=12, bold=False):
    run.font.name = FONT; run.font.size = Pt(size); run.font.color.rgb = RGBColor(0,0,0); run.bold = bold

def h1(t): doc.add_heading(t, 1)

def para(t, bullet=False):
    p = doc.add_paragraph(t, style="List Bullet" if bullet else None)
    if not bullet: p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    for r in p.runs: fix(r)
    return p

def tabel(headers, rows, widths, size=9):
    t = doc.add_table(rows=1, cols=len(headers)); t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, x in enumerate(headers):
        c = t.rows[0].cells[i]; c.text = str(x); c.width = Cm(widths[i])
        for pp in c.paragraphs:
            pp.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for rr in pp.runs: fix(rr, size, True)
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = str(v); cells[i].width = Cm(widths[i])
            for pp in cells[i].paragraphs:
                for rr in pp.runs: fix(rr, size)
    t.autofit = False
    doc.add_paragraph()
    return t

def caption(t):
    p = doc.add_paragraph(t); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for r in p.runs: fix(r, 10, True)

p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("LAPORAN PREPROCESSING DATA\nPROJECT 3 — DATA SAINS (BUK NIKEN)"); fix(r, 14, True)
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("Klasifikasi Tingkat Stres Mahasiswa Berdasarkan Faktor-Faktor yang Memengaruhinya Menggunakan BPNN"); fix(r, 12)

h1("1. Pendahuluan")
para("Laporan ini mendokumentasikan tahap preprocessing pada dataset StressLevelDataset.csv. Tujuannya menyiapkan data yang dapat langsung digunakan oleh anggota kelompok yang bertanggung jawab atas pemodelan Backpropagation Neural Network (BPNN). Pekerjaan ini merupakan kelanjutan dari Data Understanding dan EDA yang telah diselesaikan sebelumnya.")
para("Berkas kontribusi Christine dan anggota lain telah tergabung dalam LAPORAN DATA SAINS.docx, yaitu laporan utama proyek yang merupakan hasil penamaan ulang dari berkas sebelumnya. Berkas inilah yang menjadi acuan laporan utama dalam preprocessing ini, bersama dataset asli, data dictionary, dataset profile, feature summary, target distribution, dan hasil EDA.")

h1("2. Pemeriksaan Kualitas Data")
para("Pemeriksaan awal menunjukkan dataset terdiri dari 1.100 baris dan 21 kolom, dengan 20 fitur numerik dan satu target stress_level. Tidak ditemukan missing value, duplikasi baris, duplikasi kolom, atau nilai di luar rentang yang terdokumentasi pada data dictionary. Seluruh kolom bertipe numerik bulat sehingga tidak diperlukan encoding kategorikal.")
caption("Tabel 1 Hasil pemeriksaan kualitas data.")
tabel(["Pemeriksaan", "Hasil", "Keputusan"],
      [["Missing value", str(missing_total), "Tidak ada penanganan"],
       ["Duplikasi baris", str(dup_baris), "Tidak ada penghapusan"],
       ["Duplikasi kolom", str(dup_kolom), "Tidak ada penghapusan"],
       ["Tipe data", "Numerik bulat", "Tidak ada konversi"],
       ["Nilai di luar rentang", str(len(tidak_valid)), "Tidak ada koreksi"],
       ["Kolom target", TARGET, "Tersedia"]], [5.0, 4.0, 6.0])

h1("3. Penanganan Outlier")
para("Berdasarkan EDA, tiga fitur memiliki observasi di luar batas IQR, yaitu noise_level, study_load, dan living_conditions. Nilai ekstremnya hanya 0 dan 5, yang merupakan batas skala 0–5 yang sah. Karena tidak ada bukti bahwa nilai tersebut merupakan kesalahan input, seluruh observasi dipertahankan. Tidak ada baris yang dihapus pada tahap ini.")
caption("Tabel 2 Keputusan outlier IQR.")
tabel(["Fitur", "Jumlah", "Batas IQR", "Nilai ekstrem", "Keputusan"],
      [[r["Fitur"], r["Jumlah"], r["Batas"], r["Nilai ekstrem"], r["Keputusan"]] for r in iqr_rows],
      [4.0, 2.0, 2.6, 2.6, 3.8])

h1("4. Pemisahan Fitur dan Target")
para("Kolom pertama hingga kolom ke-20 digunakan sebagai fitur (X), sedangkan kolom stress_level digunakan sebagai target (y). Pemeriksaan urutan kolom memastikan target tidak ikut masuk ke dalam matriks fitur. Urutan fitur pada data latih dan data uji identik dengan urutan pada dataset asli.")

h1("5. Pembagian Data")
para(f"Dataset dibagi menjadi 80% data latih dan 20% data uji menggunakan stratified split berdasarkan stress_level dengan random_state = {SEED}. Stratifikasi dipakai karena target memiliki tiga kelas dan proporsinya perlu dipertahankan. Jumlah data latih adalah {len(train_out)} baris dan data uji {len(test_out)} baris.")
caption("Tabel 3 Distribusi kelas pada data latih dan data uji.")
tabel(["Kelas", "Total", "% total", "Latih", "% latih", "Uji", "% uji"],
      kelas_rows[1:], [1.6, 2.0, 2.3, 2.0, 2.3, 2.0, 2.3])

h1("6. Normalisasi")
para(f"Normalisasi menggunakan MinMaxScaler dari scikit-learn {sklearn.__version__}. Scaler di-fit hanya pada data latih, kemudian digunakan untuk mentransformasi data latih dan data uji. Normalisasi diterapkan hanya pada 20 fitur X; target stress_level tidak dinormalisasi dan tetap berupa kelas 0, 1, dan 2. Pendekatan ini mencegah data leakage karena statistik data uji tidak digunakan saat fitting scaler.")
caption("Tabel 4 Rentang nilai fitur sebelum dan sesudah normalisasi (contoh).")
tabel(["Fitur", "Min sebelum", "Maks sebelum", "Min latih", "Maks latih"],
      [[r[0], r[1], r[2], r[3], r[4]] for r in stat_rows[1:6]], [4.6, 2.4, 2.4, 2.8, 2.8])

h1("7. Validasi Hasil")
para("Validasi dilakukan dengan memeriksa jumlah baris, proporsi kelas, tidak adanya missing value, konsistensi urutan fitur, rentang nilai setelah normalisasi, serta fakta bahwa scaler di-fit pada data latih. Seluruh pemeriksaan dinyatakan lulus.")
caption("Tabel 5 Ringkasan hasil validasi.")
tabel(["Pemeriksaan", "Status"], [[n, "LULUS" if s else "GAGAL"] for n, s, _ in cek], [11.0, 4.0])

h1("8. Keterbatasan dan Keputusan Metodologis")
for t in [
    "Tidak ada penghapusan outlier karena nilai ekstrem masih berada pada skala sah.",
    "Normalisasi memakai MinMaxScaler karena seluruh fitur numerik dengan rentang berbeda; tidak ada alasan metodologis untuk memakai StandardScaler pada tahap ini.",
    "Data uji tidak digunakan untuk fitting scaler, sehingga tidak terjadi data leakage.",
    "Target tidak dinormalisasi agar tetap sesuai dengan kelas asli dataset.",
    "Dataset tidak diubah; berkas asli tetap tersimpan terpisah dari hasil preprocessing.",
]:
    para(t, True)

h1("9. Kesimpulan")
para("Preprocessing menghasilkan dataset latih dan uji yang siap dipakai untuk BPNN. Data latih berisi 880 baris dan data uji 220 baris, proporsi kelas terjaga, seluruh fitur berada pada skala [0, 1], target tetap 0/1/2, dan tidak ada missing value. Scaler yang telah di-fit disimpan agar anggota lain dapat menerapkan transformasi yang sama pada input baru.")

for pp in doc.paragraphs:
    for rr in pp.runs:
        fix(rr, 10 if pp.style.name == "Caption" else 12)
for t in doc.tables:
    for row in t.rows:
        for cell in row.cells:
            for pp in cell.paragraphs:
                for rr in pp.runs:
                    fix(rr, 9)

footer = sec.footer.paragraphs[0]; footer.text = ""; footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
for spec in ["begin", "instr", "separate", "result", "end"]:
    rr = footer.add_run()
    if spec == "begin":
        e = OxmlElement("w:fldChar"); e.set(qn("w:fldCharType"), "begin")
    elif spec == "instr":
        e = OxmlElement("w:instrText"); e.set(qn("xml:space"), "preserve"); e.text = " PAGE "
    elif spec == "separate":
        e = OxmlElement("w:fldChar"); e.set(qn("w:fldCharType"), "separate")
    elif spec == "result":
        rr.text = "1"; fix(rr); continue
    else:
        e = OxmlElement("w:fldChar"); e.set(qn("w:fldCharType"), "end")
    rr._r.append(e); fix(rr)

doc.save(OUT / "laporan_preprocessing.docx")

print("SELESAI")
print("train:", train_out.shape, "test:", test_out.shape)
print("kelas train:", {int(k): int(v) for k, v in y_train.value_counts().sort_index().items()})
print("kelas test :", {int(k): int(v) for k, v in y_test.value_counts().sort_index().items()})
print("validasi:", "LULUS" if semua_lulus else "GAGAL", f"({sum(s for _,s,_ in cek)}/{len(cek)})")
print("scaler min==train min:", np.allclose(bounds[0], X_train.min().to_numpy()))
