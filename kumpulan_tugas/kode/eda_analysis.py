# -*- coding: utf-8 -*-
"""
EDA — Exploratory Data Analysis
Project Data Sains (Buk Niken) | StressLevelDataset.csv

Menjalankan:
    python eda_analysis.py

Output ditulis ke folder tempat script ini berada:
    eda_summary.xlsx
    correlation_matrix.xlsx
    visualizations/
    laporan_eda.docx
    README.md (dibuat terpisah, tidak ditimpa oleh script)

TIDAK melakukan preprocessing, scaling, encoding, train-test split, atau BPNN.
"""
import hashlib
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from openpyxl import load_workbook, Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

sys.stdout.reconfigure(encoding="utf-8")

BASE = Path(__file__).resolve().parents[2]
CSV = BASE / "StressLevelDataset.csv"
OUT = Path(__file__).resolve().parent
VIZ = OUT / "visualizations"
VIZ.mkdir(parents=True, exist_ok=True)

FONT = "Times New Roman"
KATEGORI = {
    "anxiety_level": "Psikologis", "self_esteem": "Psikologis",
    "mental_health_history": "Psikologis", "depression": "Psikologis",
    "headache": "Fisiologis", "blood_pressure": "Fisiologis",
    "sleep_quality": "Fisiologis", "breathing_problem": "Fisiologis",
    "noise_level": "Lingkungan", "living_conditions": "Lingkungan",
    "safety": "Lingkungan", "basic_needs": "Lingkungan",
    "academic_performance": "Akademik", "study_load": "Akademik",
    "teacher_student_relationship": "Akademik", "future_career_concerns": "Akademik",
    "social_support": "Sosial", "peer_pressure": "Sosial",
    "extracurricular_activities": "Sosial", "bullying": "Sosial",
}
TARGET = "stress_level"

# ------------------------------------------------------------------ baca data
raw = CSV.read_bytes()
SHA = hashlib.sha256(raw).hexdigest()
df = pd.read_csv(CSV)
fitur = [c for c in df.columns if c != TARGET]
assert len(df) == 1100 and len(df.columns) == 21
assert all(c in KATEGORI for c in fitur)

n = len(df)
target_counts = df[TARGET].value_counts().sort_index()
target_pct = (target_counts / n * 100).round(2)
missing = int(df.isna().sum().sum())
dup_baris = int(df.duplicated().sum())
dup_kolom = int(sum(1 for i in range(df.shape[1]) for j in range(i + 1, df.shape[1])
                    if df.iloc[:, i].equals(df.iloc[:, j])))

# statistik deskriptif
desc = []
for i, c in enumerate(fitur, 1):
    s = df[c]
    desc.append({
        "No": i, "Fitur": c, "Kategori": KATEGORI[c], "n": int(s.count()),
        "Unik": int(s.nunique()), "Min": int(s.min()), "Q1": float(s.quantile(.25)),
        "Median": float(s.median()), "Mean": float(s.mean()), "Std": float(s.std()),
        "Q3": float(s.quantile(.75)), "Maks": int(s.max()), "Nol": int((s == 0).sum()),
    })
desc_df = pd.DataFrame(desc)

# korelasi
corr = df.corr(numeric_only=True)
corr_fit = corr.loc[fitur, fitur]
corr_target = corr[TARGET].drop(TARGET).sort_values(key=abs, ascending=False)
pasangan = []
cols = list(corr_fit.columns)
for i in range(len(cols)):
    for j in range(i + 1, len(cols)):
        r = float(corr_fit.iloc[i, j])
        if abs(r) >= 0.5:
            pasangan.append({"Fitur 1": cols[i], "Fitur 2": cols[j], "Pearson r": round(r, 4),
                             "Arah": "positif" if r > 0 else "negatif",
                             "Kekuatan": "sangat kuat" if abs(r) >= .7 else "kuat"})
pasangan_df = pd.DataFrame(pasangan).sort_values("Pearson r", key=abs, ascending=False)

# IQR
iqr_rows = []
for c in fitur:
    q1, q3 = df[c].quantile([.25, .75])
    i = q3 - q1
    lo, hi = q1 - 1.5 * i, q3 + 1.5 * i
    mask = (df[c] < lo) | (df[c] > hi)
    nilai = sorted(int(x) for x in df.loc[mask, c].unique())
    iqr_rows.append({
        "Fitur": c, "Q1": float(q1), "Q3": float(q3), "IQR": float(i),
        "Batas bawah": float(lo), "Batas atas": float(hi),
        "Jumlah outlier": int(mask.sum()), "Persentase (%)": round(mask.mean() * 100, 2),
        "Nilai ekstrem": ", ".join(str(x) for x in nilai) if nilai else "-",
        "Keputusan": ("Masih dalam skala sah 0–5; dipertahankan" if nilai and max(nilai) <= 5 else
                      "Tidak ada outlier IQR" if not nilai else "Perlu peninjauan"),
    })
iqr_df = pd.DataFrame(iqr_rows)

# ------------------------------------------------------------------ visualisasi
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                     "axes.edgecolor": "black", "axes.labelcolor": "black",
                     "text.color": "black", "xtick.color": "black", "ytick.color": "black",
                     "figure.facecolor": "white", "axes.facecolor": "white"})


def simpan(nama):
    p = VIZ / nama
    plt.tight_layout()
    plt.savefig(p, dpi=150, bbox_inches="tight")
    plt.close()
    return p


# target
fig, ax = plt.subplots(figsize=(7, 4))
ax.bar([str(k) for k in target_counts.index], target_counts.values, color="#dddddd", edgecolor="black")
ax.set_title("Distribusi Kelas Target stress_level")
ax.set_xlabel("Kelas stress_level")
ax.set_ylabel("Jumlah observasi")
for k, v in target_counts.items():
    ax.text(str(k), v + 5, str(v), ha="center")
target_img = simpan("target_distribution.png")

# histogram per fitur
hist_imgs = {}
for c in fitur:
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(df[c], bins=min(int(df[c].nunique()), 20), color="#dddddd", edgecolor="black")
    ax.set_title(f"Distribusi {c}")
    ax.set_xlabel(c)
    ax.set_ylabel("Frekuensi")
    hist_imgs[c] = simpan(f"dist_{c}.png")

# boxplot per fitur
box_imgs = {}
for c in fitur:
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.boxplot(df[c], vert=True, widths=.5, patch_artist=True,
               boxprops=dict(facecolor="#eeeeee", edgecolor="black"),
               whiskerprops=dict(color="black"), capprops=dict(color="black"),
               medianprops=dict(color="black"), flierprops=dict(marker="o", markerfacecolor="black",
                                                                 markeredgecolor="black", markersize=3))
    ax.set_title(f"Boxplot {c}")
    ax.set_ylabel(c)
    ax.set_xticks([])
    box_imgs[c] = simpan(f"boxplot_{c}.png")

# boxplot per kelas target
bytarget_imgs = {}
for c in fitur:
    fig, ax = plt.subplots(figsize=(7, 4))
    groups = [df.loc[df[TARGET] == k, c].values for k in sorted(df[TARGET].unique())]
    ax.boxplot(groups, patch_artist=True,
               boxprops=dict(facecolor="#eeeeee", edgecolor="black"),
               whiskerprops=dict(color="black"), capprops=dict(color="black"),
               medianprops=dict(color="black"), flierprops=dict(marker="o", markerfacecolor="black",
                                                                 markeredgecolor="black", markersize=3))
    ax.set_title(f"Distribusi {c} berdasarkan kelas stress_level")
    ax.set_xlabel("Kelas stress_level")
    ax.set_ylabel(c)
    ax.set_xticklabels([str(k) for k in sorted(df[TARGET].unique())])
    bytarget_imgs[c] = simpan(f"boxplot_by_target_{c}.png")

# heatmap korelasi (grayscale)
fig, ax = plt.subplots(figsize=(11, 9))
im = ax.imshow(corr_fit.values, cmap="gray_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(cols))); ax.set_yticks(range(len(cols)))
ax.set_xticklabels(cols, rotation=90, fontsize=7); ax.set_yticklabels(cols, fontsize=7)
ax.set_title("Matriks Korelasi Pearson antar Fitur")
plt.colorbar(im, ax=ax, label="Pearson r")
heat_img = simpan("correlation_heatmap.png")

# korelasi dengan target
fig, ax = plt.subplots(figsize=(7, 8))
vals = corr_target.sort_values()
ax.barh(vals.index, vals.values, color="#dddddd", edgecolor="black")
ax.axvline(0, color="black", linewidth=.8)
ax.set_title("Korelasi Pearson Fitur dengan stress_level")
ax.set_xlabel("Pearson r")
ax.set_ylabel("Fitur")
corr_target_img = simpan("correlation_with_target.png")

# ------------------------------------------------------------------ Excel
thin = Side(style="thin", color="000000")
BORDER = Border(left=thin, right=thin, top=thin, bottom=thin)
FILL = PatternFill(fill_type="solid", fgColor="FFFFFF")
FHEAD = Font(name=FONT, size=12, bold=True, color="000000")
FBODY = Font(name=FONT, size=12, color="000000")


def tulis_excel(path, sheets):
    wb = Workbook()
    wb.remove(wb.active)
    for nama, frame in sheets:
        ws = wb.create_sheet(nama[:31])
        for j, col in enumerate(frame.columns, 1):
            ws.cell(1, j, col)
        for i, row in enumerate(frame.itertuples(index=False), 2):
            for j, val in enumerate(row, 1):
                ws.cell(i, j, val)
        for row in ws.iter_rows():
            for c in row:
                head = c.row == 1
                c.font = FHEAD if head else FBODY
                c.fill = FILL
                c.border = BORDER
                num = isinstance(c.value, (int, float, np.integer, np.floating))
                c.alignment = Alignment(horizontal="center" if head else ("right" if num else "left"),
                                        vertical="center", wrap_text=True)
        ws.freeze_panes = "A2"
        for col in range(1, ws.max_column + 1):
            vals = [len(str(ws.cell(r, col).value)) for r in range(1, ws.max_row + 1)
                    if ws.cell(r, col).value is not None]
            ws.column_dimensions[get_column_letter(col)].width = min(max(max(vals) + 2 if vals else 10, 11), 55)
    wb.save(path)


ringkasan = pd.DataFrame([
    ["Sumber data", CSV.name, "Dataset asli, tidak diubah"],
    ["SHA-256", SHA, "Integritas berkas"],
    ["Jumlah baris", n, "_seluruh observasi_"],
    ["Jumlah kolom", df.shape[1], "20 fitur + 1 target"],
    ["Jumlah fitur", len(fitur), "Semua numerik"],
    ["Target", TARGET, "3 kelas: 0, 1, 2"],
    ["Missing value", missing, "Tidak ada"],
    ["Duplikasi baris", dup_baris, "Tidak ada"],
    ["Duplikasi kolom", dup_kolom, "Tidak ada"],
    ["Pasangan korelasi |r| >= 0,5", len(pasangan_df), f"dari {len(fitur)*(len(fitur)-1)//2} pasangan"],
    ["Fitur dengan outlier IQR", int((iqr_df['Jumlah outlier'] > 0).sum()), "Tidak dihapus; masih dalam skala sah"],
    ["Preprocessing", "Belum dilakukan", "Sesuai batasan tahap EDA"],
], columns=["Butir", "Nilai", "Keterangan"])

dist_target = pd.DataFrame({
    "Kelas": target_counts.index,
    "Jumlah": target_counts.values,
    "Persentase (%)": target_pct.values,
    "Keterangan": ["Arti kelas belum diverifikasi"] * len(target_counts),
})
total_row = pd.DataFrame([{"Kelas": "TOTAL", "Jumlah": n, "Persentase (%)": 100.00,
                           "Keterangan": "Nilai asli 100,00%; jumlah terbulatan 100,01%"}])
dist_target = pd.concat([dist_target, total_row], ignore_index=True)

korelasi_target_df = pd.DataFrame({
    "Fitur": corr_target.index,
    "Pearson r dengan target": [round(float(v), 4) for v in corr_target.values],
    "Arah": ["positif" if v > 0 else "negatif" for v in corr_target.values],
    "Kekuatan": ["sangat kuat" if abs(v) >= .7 else "kuat" if abs(v) >= .5 else "sedang" if abs(v) >= .3 else "lemah"
                 for v in corr_target.values],
})

keterbatasan = pd.DataFrame([
    ["Sumber", "Kartu Kaggle tidak mencantumkan tahun/lokasi pengumpulan."],
    ["Populasi", "Artikel sekunder menyebut siswa SMA/kuliah di Dharan, Nepal (15–24 tahun); belum terverifikasi dari sumber primer."],
    ["Periode", "Juni–Oktober 2022 menurut Liu & Yu (2026); mean di artikel tersebut berbeda dengan CSV, jadi tidak dipakai untuk angka."],
    ["Kelas target", "Arti 0/1/2 belum didokumentasikan; tidak diartikan rendah/sedang/tinggi."],
    ["Korelasi", "Korelasi tinggi menunjukkan asosiasi, bukan sebab-akibat."],
    ["Multikolinearitas", "156 dari 190 pasangan fitur memiliki |r| >= 0,5; interpretasi model perlu hati-hati."],
    ["Outlier", "IQR menandai nilai 0/5 pada skala 0–5 yang sah; tidak dihapus."],
], columns=["Topik", "Keterbatasan"])

tulis_excel(OUT / "eda_summary.xlsx", [
    ("Ringkasan", ringkasan),
    ("Distribusi Target", dist_target),
    ("Statistik Deskriptif", desc_df),
    ("Korelasi Target", korelasi_target_df),
    ("IQR Outlier", iqr_df),
    ("Korelasi Tinggi", pasangan_df),
    ("Keterbatasan", keterbatasan),
])

# matriks korelasi
corr_out = corr_fit.round(4).reset_index().rename(columns={"index": "Fitur"})
tulis_excel(OUT / "correlation_matrix.xlsx", [("Pearson", corr_out)])

# ------------------------------------------------------------------ Word
doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21), Cm(29.7)
sec.top_margin = sec.bottom_margin = sec.left_margin = sec.right_margin = Cm(3)
sec.header_distance = sec.footer_distance = Cm(1.5)


def rpr_font(rPr):
    rf = rPr.find(qn("w:rFonts"))
    if rf is None:
        rf = OxmlElement("w:rFonts"); rPr.insert(0, rf)
    for a in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rf.set(qn(a), FONT)
    for tag, val in (("w:sz", "24"), ("w:szCs", "24"), ("w:color", "000000")):
        el = rPr.find(qn(tag))
        if el is None:
            el = OxmlElement(tag); rPr.append(el)
        el.set(qn("w:val"), val)
    for tag in ("w:highlight", "w:shd"):
        for e in rPr.findall(qn(tag)):
            rPr.remove(e)


def fix(run):
    rpr_font(run._r.get_or_add_rPr())
    run.font.name = FONT; run.font.size = Pt(12); run.font.color.rgb = RGBColor(0, 0, 0)


for st in doc.styles:
    try:
        rpr_font(st.element.get_or_add_rPr())
        st.font.name = FONT; st.font.size = Pt(12); st.font.color.rgb = RGBColor(0, 0, 0)
    except Exception:
        pass
for nm in ("Title", "Heading 1", "Heading 2"):
    doc.styles[nm].font.bold = True
doc.styles["Normal"].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("LAPORAN EXPLORATORY DATA ANALYSIS (EDA)\nPROJECT 3 — DATA SAINS (BUK NIKEN)")
r.bold = True; fix(r)
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("Klasifikasi Tingkat Stres Mahasiswa Berdasarkan Faktor-Faktor yang Memengaruhinya Menggunakan BPNN")
r.italic = True; fix(r)

info = doc.add_table(rows=4, cols=2); info.style = "Table Grid"
for i, (a, b) in enumerate([
    ("Sumber data", "StressLevelDataset.csv (1.100 baris, 21 kolom)"),
    ("Tanggal analisis", "4 Desember 2026"),
    ("Lingkup", "EDA saja; tanpa preprocessing, split, atau pemodelan"),
    ("Alat", "Python: pandas, numpy, matplotlib, openpyxl, python-docx"),
]):
    info.cell(i, 0).text = a; info.cell(i, 1).text = b
    info.cell(i, 0).paragraphs[0].runs[0].bold = True


def h1(t): doc.add_heading(t, 1)


def para(t, bullet=False):
    p = doc.add_paragraph(t, style="List Bullet" if bullet else None)
    if not bullet:
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    return p


def table(headers, rows, widths=None):
    t = doc.add_table(rows=1, cols=len(headers)); t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, x in enumerate(headers):
        t.rows[0].cells[i].text = str(x)
        t.rows[0].cells[i].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        t.rows[0].cells[i].paragraphs[0].runs[0].bold = True
    for row in rows:
        cells = t.add_row().cells
        for i, x in enumerate(row):
            cells[i].text = str(x)
    if widths:
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Cm(w)
    t.autofit = False
    doc.add_paragraph()
    return t


def gambar(path, caption, width=14):
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(str(path), width=Cm(width))
    c = doc.add_paragraph(caption); c.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for r in c.runs: r.italic = True

h1("1. Pendahuluan")
para("Laporan ini menyajikan hasil Exploratory Data Analysis (EDA) terhadap dataset StressLevelDataset.csv. Tujuannya adalah memahami distribusi target, karakteristik 20 fitur, hubungan antarfitur, serta potensi nilai ekstrem sebelum tahap preprocessing dan pemodelan BPNN. Sesuai batasan tugas, tidak ada preprocessing, scaling, encoding, pembagian data, atau pelatihan model yang dilakukan pada tahap ini.")

h1("2. Sumber Data dan Metode")
para("Dataset dibaca langsung dari berkas asli StressLevelDataset.csv dengan Python (pandas). Seluruh angka dihitung dari berkas tersebut. Statistik deskriptif mencakup jumlah nilai unik, minimum, kuartil pertama, median, rata-rata, simpangan baku, kuartil ketiga, maksimum, dan jumlah nilai nol. Korelasi dihitung menggunakan Pearson. Deteksi potensi outlier memakai aturan IQR (Q1 − 1,5×IQR dan Q3 + 1,5×IQR). Visualisasi dibuat dengan matplotlib menggunakan skala abu-abu agar tidak memakai warna dekoratif.")

h1("3. Struktur dan Kualitas Data")
table(["Aspek", "Hasil"],
      [["Observasi", n], ["Kolom", df.shape[1]], ["Fitur", len(fitur)], ["Target", TARGET],
       ["Missing value", missing], ["Duplikat baris", dup_baris], ["Duplikat kolom", dup_kolom],
       ["Tipe data", "Seluruh kolom numerik bulat"]], [6, 9])
para("Dataset bersih secara struktural: tidak ada nilai kosong, baris ganda, maupun kolom identik. Hal ini konsisten dengan dokumentasi Data Understanding yang sebelumnya sudah divalidasi (35/35 pemeriksaan lulus).")

h1("4. Distribusi Target stress_level")
table(["Kelas", "Jumlah", "Persentase (%)", "Keterangan"],
      [[int(k), int(target_counts[k]), f"{target_pct[k]:.2f}%", "Arti kelas belum diverifikasi"]
       for k in target_counts.index] +
      [["TOTAL", n, "100,00%", "Nilai asli"],
       ["Jumlah terbulatkan", "–", f"{target_pct.sum():.2f}%", "Efek pembulatan dua desimal"]], [3.2, 2.6, 3.2, 6])
gambar(target_img, "Gambar 4.1 Distribusi kelas target stress_level.")
para(f"Kelas 0 memiliki {target_counts[0]} observasi ({target_pct[0]:.2f}%), kelas 1 {target_counts[1]} ({target_pct[1]:.2f}%), dan kelas 2 {target_counts[2]} ({target_pct[2]:.2f}%). Distribusi tergolong seimbang. Jumlah persentase setelah pembulatan {target_pct.sum():.2f}% merupakan efek pembulatan dari nilai asli 100,00%. Label numerik tidak diartikan sebagai rendah, sedang, atau tinggi karena sumber belum mendokumentasikannya.")

h1("5. Statistik Deskriptif Fitur")
table(["Fitur", "Min", "Maks", "Mean", "Median", "Std"],
      [[d["Fitur"], d["Min"], d["Maks"], f"{d['Mean']:.3f}", f"{d['Median']:.2f}", f"{d['Std']:.3f}"]
       for d in desc], [4.6, 1.7, 1.7, 2.4, 2.4, 2.2])
para("Skala fitur beragam: `mental_health_history` biner 0–1, `social_support` 0–3, `blood_pressure` 1–3, sebagian besar fitur 0–5, dan tiga fitur berskala lebar (`anxiety_level` 0–21, `self_esteem` 0–30, `depression` 0–27). Perbedaan skala ini relevan untuk tahap normalisasi berikutnya, tetapi tidak dilakukan sekarang.")

h1("6. Distribusi Fitur")
for no, c in enumerate(["anxiety_level", "self_esteem", "sleep_quality", "future_career_concerns"], 1):
    gambar(hist_imgs[c], f"Gambar 6.{no} Histogram {c}. Sumbu x menunjukkan nilai fitur; sumbu y menunjukkan frekuensi.", 12)
para("Histogram seluruh 20 fitur disimpan sebagai berkas terpisah di folder visualizations/ dengan nama dist_<fitur>.png. Secara umum, fitur berskala 0–5 menunjukkan scattered frequency pada kategori 0 sampai 5, sedangkan fitur berskala lebar memiliki rentang nilai lebih panjang. Interpretasi arah skala mengikuti dokumentasi Data Understanding dan referensi fitur yang sudah diverifikasi; untuk beberapa fitur lingkungan arah skala masih perlu konfirmasi.")

h1("7. Distribusi Fitur Berdasarkan Kelas Target")
table(["Fitur", "Kelas 0", "Kelas 1", "Kelas 2"],
      [[c] + [f"{df.loc[df[TARGET]==k, c].mean():.3f}" for k in sorted(df[TARGET].unique())]
       for c in ["anxiety_level", "self_esteem", "mental_health_history", "depression", "sleep_quality",
                 "study_load", "teacher_student_relationship", "future_career_concerns", "social_support", "bullying"]],
      [5.2, 3.2, 3.2, 3.4])
para("Rata-rata tiap fitur menunjukkan pola yang berbeda antarkelas. Misalnya, rata-rata self_esteem menurun dari 25,252 pada kelas 0 menjadi 8,780 pada kelas 2, sedangkan rata-rata bullying meningkat dari 1,255 menjadi 4,054. Ini adalah asosiasi deskriptif, bukan bukti sebab-akibat.")
for no, c in enumerate(["anxiety_level", "self_esteem"], 1):
    gambar(bytarget_imgs[c], f"Gambar 7.{no} Boxplot {c} berdasarkan kelas stress_level.", 12)
para("Boxplot seluruh fitur berdasarkan kelas target tersedia sebagai boxplot_by_target_<fitur>.png.")

h1("8. Matriks Korelasi")
gambar(heat_img, "Gambar 8.1 Matriks korelasi Pearson antar 20 fitur (skala abu-abu).", 14)
table(["No", "Fitur 1", "Fitur 2", "Pearson r"],
      [[i, r["Fitur 1"], r["Fitur 2"], f"{r['Pearson r']:.4f}"]
       for i, (_, r) in enumerate(pasangan_df.head(10).iterrows(), 1)], [1.4, 4.2, 5.2, 3.2])
para(f"Terdapat {len(pasangan_df)} dari {len(fitur)*(len(fitur)-1)//2} pasangan fitur dengan |r| ≥ 0,5. Pasangan terkuat adalah blood_pressure–social_support (r = {corr_fit.loc['blood_pressure','social_support']:.4f}) dan anxiety_level–future_career_concerns (r = {corr_fit.loc['anxiety_level','future_career_concerns']:.4f}). Korelasi tinggi menunjukkan kovariasi, bukan hubungan sebab-akibat. Multikolinearitas ini perlu diperhatikan saat memilih fitur dan menafsirkan model BPNN.")
gambar(corr_target_img, "Gambar 8.2 Korelasi Pearson tiap fitur dengan stress_level.", 12)
para("Korelasi dengan target tertinggi adalah self_esteem (r = %.4f) dan bullying (r = %.4f). Ini tetap merupakan asosiasi, bukan klaim kausal." % (corr_target['self_esteem'], corr_target['bullying']))

h1("9. Potensi Outlier dan Pemeriksaan IQR")
table(["Fitur", "Batas bawah", "Batas atas", "Jumlah", "%", "Nilai ekstrem"],
      [[r["Fitur"], f"{r['Batas bawah']:.1f}", f"{r['Batas atas']:.1f}", r["Jumlah outlier"],
        f"{r['Persentase (%)']:.2f}%", r["Nilai ekstrem"]]
       for _, r in iqr_df[iqr_df["Jumlah outlier"] > 0].iterrows()], [4.4, 2.5, 2.5, 1.8, 1.8, 3.0])
gambar(box_imgs["noise_level"], "Gambar 9.1 Boxplot noise_level. Titik di luar whisker adalah nilai 0 dan 5 pada skala 0–5.", 11)
para("Tiga fitur memiliki tanda IQR: noise_level (173 observasi), study_load (165), dan living_conditions (62). Nilai ekstremnya hanya 0 dan 5, yang merupakan batas skala 0–5 yang sah menurut dokumentasi variabel. Dengan demikian ini adalah outlier statistik, bukan terbukti sebagai kesalahan data. Sesuai batasan tugas, tidak ada nilai yang dihapus atau diganti.")

h1("10. Keterbatasan EDA")
for t in [
    "Kartu dataset Kaggle tidak menyebut tahun, lokasi, dan metode pengumpulan data.",
    "Arti kelas stress_level 0/1/2 belum didokumentasikan.",
    "Arah skala beberapa fitur lingkungan dan academic_performance belum terverifikasi.",
    "Artikel sekunder Liu & Yu (2026) menyebut periode Juni–Oktober 2022, tetapi mean di artikel berbeda dengan CSV; tidak dipakai untuk angka.",
    "Korelasi sangat tinggi antarfitur menunjukkan multikolinearitas; interpretasi sebab-akibat tidak diperbolehkan.",
    "EDA ini tidak melakukan preprocessing, sehingga semua angka masih berdasarkan data mentah.",
]:
    para(t, True)

h1("11. Kesimpulan")
para("Dataset terdiri dari 1.100 observasi dan 21 kolom dengan kualitas struktural baik. Target tiga kelas seimbang. Seluruh fitur numerik dengan skala beragam, korelasi antarfitur sangat kuat, dan tiga fitur memiliki nilai IQR-ekstrem yang masih berada pada skala sah. Temuan ini menjadi dasar pertimbangan preprocessing berikutnya: normalisasi/standardisasi, perhatian terhadap multikolinearitas, dan tidak menghapus nilai ekstrem tanpa bukti kesalahan data.")

# finalisasi format Word
for pp in doc.paragraphs:
    if pp.style.name.startswith("Heading"):
        pp.alignment = WD_ALIGN_PARAGRAPH.LEFT
        for rr in pp.runs:
            rr.bold = True; fix(rr)
    else:
        if pp.text.strip() and pp.alignment != WD_ALIGN_PARAGRAPH.CENTER:
            pp.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        for rr in pp.runs:
            fix(rr)
for t in doc.tables:
    for row in t.rows:
        for cell in row.cells:
            for pp in cell.paragraphs:
                for rr in pp.runs:
                    fix(rr)

footer = sec.footer.paragraphs[0]
footer.text = ""; footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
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

doc.save(OUT / "laporan_eda.docx")

print("SELESAI")
print("Baris x kolom:", df.shape)
print("Target:", target_counts.to_dict(), "persentase:", target_pct.to_dict(), "jumlah terbulatkan:", round(target_pct.sum(), 2))
print("Missing:", missing, "duplikat baris:", dup_baris, "duplikat kolom:", dup_kolom)
print("Pasangan |r|>=0,5:", len(pasangan_df), "dari", len(fitur)*(len(fitur)-1)//2)
print("Korelasi teratas:", pasangan_df.head(3)[["Fitur 1","Fitur 2","Pearson r"]].values.tolist())
print("Fitur dengan IQR outlier:", iqr_df[iqr_df["Jumlah outlier"]>0][["Fitur","Jumlah outlier"]].values.tolist())
print("Grafik dibuat:", len(list(VIZ.glob("*"))))
