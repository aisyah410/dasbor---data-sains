# -*- coding: utf-8 -*-
"""
Aplikasi Skrining Tingkat Stres Pelajar — BPNN Model 3b (20-32-16-8-3)
Project 3 / Data Sains / Teknik Informatika UMRAH

Fitur antarmuka:
  • Gradasi warna dinamis (animated gradient)
  • Efek "gravity": blob gradasi yang jatuh (bisa dimatikan)
  • Navbar tetap di atas (header default Streamlit disembunyikan)
  • Mode terang / gelap yang bisa ditukar kapan saja (CSS toggle)
  • 20 fitur dalam 5 tab + validasi input + hasil probabilitas

Cara jalankan:  streamlit run app.py
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Skrining Stres Pelajar • BPNN",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed",
)

BASE = Path(__file__).resolve().parent
FEATURES = json.loads((BASE / "feature_names.json").read_text(encoding="utf-8"))
scaler = joblib.load(BASE / "scaler.pkl")
model = joblib.load(BASE / "model_3b.pkl")

_df_data = pd.read_csv(BASE / "StressLevelDataset.csv")
MEANS = {c: float(_df_data[c].mean()) for c in FEATURES}

if "last_pred" not in st.session_state:
    st.session_state.last_pred = None
if "proba" not in st.session_state:
    st.session_state.proba = None
if "last_values" not in st.session_state:
    st.session_state.last_values = {}
if "selected_class" not in st.session_state:
    st.session_state.selected_class = None

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700;800&display=swap');
:root {
    --bg-a:#eef2ff; --bg-b:#f5f3ff; --bg-c:#fdf2f8;
    --ink:#0f172a; --muted:#475569; --card:rgba(255,255,255,.78);
    --card-border:rgba(255,255,255,.95); --nav:rgba(255,255,255,.80);
    --shadow:0 24px 60px rgba(15,23,42,.12); --accent:#4f46e5; --accent2:#db2777;
    --accent-soft:#eef2ff; --track:rgba(15,23,42,.07); --warn:#b45309;
}
html:has(#mode-gelap:target) {
    --bg-a:#070b1a; --bg-b:#111a35; --bg-c:#1b1740;
    --ink:#f1f5f9; --muted:#9aa8c2; --card:rgba(15,23,42,.72);
    --card-border:rgba(148,163,184,.16); --nav:rgba(3,7,20,.86);
    --shadow:0 24px 60px rgba(0,0,0,.50); --accent:#a5b4fc; --accent2:#f9a8d4;
    --accent-soft:#252253; --track:rgba(226,232,240,.09); --warn:#fbbf24;
}

html, body, [data-testid="stApp"], [data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg, var(--bg-a), var(--bg-b), var(--bg-c)) !important;
    background-size: 320% 320% !important; background-attachment: fixed !important;
    animation: gradientShift 22s ease infinite; color: var(--ink) !important;
}
@keyframes gradientShift { 0%{background-position:0% 50%} 50%{background-position:100% 50%} 100%{background-position:0% 50%} }
[data-testid="stHeader"] { display:none !important; }
.stMainBlockContainer { padding-top:104px; padding-bottom:5rem; max-width:1180px; }
.stMainBlockContainer {
    color: var(--ink); font-family:'Poppins', system-ui, -apple-system, sans-serif !important;
}
.stMainBlockContainer * { color: var(--ink); }
.stMainBlockContainer .result-card, .stMainBlockContainer .result-card * { color:#ffffff !important; }
.stMainBlockContainer .badge, .stMainBlockContainer .tag { color:var(--accent) !important; }
.note { color:var(--muted) !important; }
.stMainBlockContainer .stCaption, .stMainBlockContainer [data-testid="stCaptionContainer"],
.stMainBlockContainer .stCaption p, .stMainBlockContainer [data-testid="stCaptionContainer"] p {
    color: var(--muted) !important; font-size:.83rem !important;
}

/* navbar */
.custom-nav {
    position:fixed; top:0; left:0; right:0; height:72px; z-index:1000;
    display:flex; align-items:center; justify-content:center; gap:8px; padding:0 28px; background:var(--nav);
    backdrop-filter:blur(24px); -webkit-backdrop-filter:blur(24px);
    border-bottom:1px solid var(--card-border); box-shadow:0 8px 30px rgba(15,23,42,.06);
}
.nav-center { display:flex; align-items:center; gap:16px; }
.nav-brand { display:flex; align-items:center; gap:10px; font-weight:800; font-size:1rem; white-space:nowrap; letter-spacing:-.02em; }
.nav-logo { width:36px; height:36px; border-radius:12px; display:grid; place-items:center; font-size:19px;
            background:linear-gradient(135deg,var(--accent),var(--accent2)); box-shadow:0 8px 18px rgba(79,70,229,.30); }
.nav-brand small { font-weight:600; color:var(--muted); font-size:.7rem; }
.nav-links { display:flex; gap:6px; }
.nav-links a { color:var(--ink); text-decoration:none; font-weight:600; font-size:.82rem;
               padding:8px 15px; border-radius:999px; transition:.2s; white-space:nowrap;
               background:var(--track); border:1px solid var(--card-border); }
.nav-links a.active, .nav-links a:hover { background:var(--accent-soft); color:var(--accent);
               border-color:var(--accent); box-shadow:0 4px 12px rgba(79,70,229,.12); }
.hash-target { position:fixed; top:0; left:0; width:0; height:0; visibility:hidden; pointer-events:none; }
.nav-btn { position:absolute; right:28px; cursor:pointer; user-select:none; white-space:nowrap; padding:9px 13px;
           border-radius:999px; font-weight:700; font-size:.95rem; line-height:1; background:var(--card);
           color:var(--ink); border:1px solid var(--card-border); box-shadow:var(--shadow);
           transition:.2s; text-decoration:none; }
.nav-btn:hover { transform:translateY(-2px); border-color:var(--accent); }
@media (max-width:900px) { .nav-brand small{display:none} .nav-links a{padding:8px 8px;font-size:.8rem} }
html:has(#mode-gelap:target) .mode-gelap-btn { display:none; }
html:not(:has(#mode-gelap:target)) .mode-terang-btn { display:none; }

/* widget rapat + mengikuti tema */
.stMainBlockContainer .stVerticalBlock { row-gap:4px !important; }
.stMainBlockContainer [data-testid="stSlider"] label,
.stMainBlockContainer [data-testid="stSlider"] label p {
    font-size:.78rem !important; line-height:1.25 !important; margin:0 !important;
}
.stMainBlockContainer [data-testid="stSlider"] > div > div {
    padding-top:4px !important; padding-bottom:10px !important;
}
.stMainBlockContainer [data-testid="stSlider"] > div > div > div:nth-child(3) {
    display:none !important;
}
.stMainBlockContainer [data-testid="stTabPanel"] { padding-top:8px !important; }
.stMainBlockContainer [data-testid="stSelectbox"] label,
.stMainBlockContainer [data-testid="stSelectbox"] label p {
    font-size:.78rem !important; line-height:1.25 !important; margin:0 !important;
}
.stMainBlockContainer .stSelectbox [role="group"] { height:32px !important; min-height:32px !important; }
html:has(#mode-gelap:target) .stSelectbox [role="group"],
html:has(#mode-gelap:target) .stMainBlockContainer input[type="number"],
html:has(#mode-gelap:target) .stMainBlockContainer input[type="text"] {
    background:rgba(15,23,42,.72) !important; border-color:rgba(148,163,184,.20) !important;
    color:var(--ink) !important;
}
html:has(#mode-gelap:target) .stSelectbox input { color:var(--ink) !important; background:transparent !important; }
html:has(#mode-gelap:target) [data-testid="stExpander"] {
    background:var(--card) !important; border-color:var(--card-border) !important;
}

/* kartu kaca */
.glass { background:var(--card); border:1px solid var(--card-border); border-radius:24px;
         padding:26px 30px; box-shadow:var(--shadow); backdrop-filter:blur(18px);
         -webkit-backdrop-filter:blur(18px); margin-bottom:20px; transition:transform .25s ease, box-shadow .25s ease; }
.glass:hover { transform:translateY(-2px); box-shadow:0 30px 70px rgba(15,23,42,.16); }
.hero h1 { font-size:2.5rem; margin:0 0 8px 0; font-weight:800; letter-spacing:-.035em;
           background:linear-gradient(90deg,var(--accent),var(--accent2));
           -webkit-background-clip:text; background-clip:text; color:transparent !important;
           -webkit-text-fill-color:transparent !important; }
.hero p { color:var(--muted) !important; margin:0; font-size:1rem; }
.hero-eyebrow { font-size:.72rem; font-weight:800; letter-spacing:.18em; text-transform:uppercase;
                color:var(--accent) !important; margin-bottom:8px; }
.badge { display:inline-block; padding:6px 13px; border-radius:999px; margin:14px 6px 0 0;
         background:var(--accent-soft); border:1px solid var(--card-border); font-size:.76rem; font-weight:700; }
.stat-row { display:grid; grid-template-columns:repeat(3,1fr); gap:12px; margin-top:20px; }
.stat { background:var(--track); border-radius:16px; padding:14px; text-align:center; }
.stat b { display:block; font-size:1.4rem; color:var(--accent) !important; letter-spacing:-.02em; }
.stat span { font-size:.74rem; color:var(--muted); }
.disclaimer { border-left:4px solid var(--warn);
              background:linear-gradient(90deg, color-mix(in srgb,var(--warn) 10%, transparent), var(--card)); }
.disclaimer b { color:var(--warn) !important; }

/* kartu hasil */
.result-card { border-radius:26px; padding:28px 32px; margin:10px 0 20px; position:relative; overflow:hidden;
   background:linear-gradient(125deg, var(--result), color-mix(in srgb, var(--result) 60%, #0f172a));
   box-shadow:0 24px 50px color-mix(in srgb, var(--result) 32%, transparent); }
.result-card::after { content:''; position:absolute; right:-40px; top:-70px; width:220px; height:220px;
                      border-radius:50%; background:rgba(255,255,255,.12); }
.result-top { display:flex; align-items:center; gap:10px; }
.result-icon { width:38px; height:38px; border-radius:12px; background:rgba(255,255,255,.20);
               display:grid; place-items:center; font-size:19px; }
.result-card .cap { font-size:.78rem; text-transform:uppercase; letter-spacing:.16em; opacity:.85; font-weight:700; }
.result-card .cls { font-size:2.2rem; font-weight:800; margin:12px 0 8px; letter-spacing:-.03em; }
.result-main { display:flex; align-items:center; justify-content:space-between; gap:20px; position:relative; z-index:1; }
.result-card .conf { font-size:.95rem; opacity:.94; }
.conf-ring { width:74px; height:74px; border-radius:50%; flex:none; display:grid; place-items:center;
             background:conic-gradient(#fff calc(var(--pct)*1%), rgba(255,255,255,.22) 0); }
.conf-inner { width:58px; height:58px; border-radius:50%; background:rgba(15,23,42,.26);
              display:grid; place-items:center; font-weight:800; font-size:.9rem; }

/* bar probabilitas */
.bar-row { display:flex; align-items:center; gap:12px; margin:10px 0; font-size:.86rem; }
.bar-row .lbl { width:235px; flex:none; font-weight:600; }
.bar-row .track { flex:1; height:12px; border-radius:999px; background:var(--track); overflow:hidden; }
.bar-row .fill { height:100%; border-radius:999px; display:block;
                 background-image:linear-gradient(90deg,rgba(255,255,255,.35),transparent); }
.bar-row .pct { width:70px; flex:none; text-align:right; font-weight:800; }
.tag { display:inline-block; background:var(--accent-soft); border-radius:9px; padding:4px 10px;
       font-size:.76rem; font-weight:700; margin:3px 4px 3px 0; }

/* grafik */
.chart-card { padding:18px 22px; }
.chart-title { font-weight:800; font-size:1.1rem; margin-bottom:3px; letter-spacing:-.02em; }
.chart-sub { color:var(--muted); font-size:.82rem; margin-bottom:16px; }
.c-row { display:grid; grid-template-columns:180px 1fr 66px; align-items:center; gap:14px; margin:4px 0; }
.c-label { font-size:.8rem; font-weight:600; }
.c-label small { display:block; font-size:.66rem; color:var(--muted); font-weight:500; margin-top:1px; }
.c-track { position:relative; height:10px; background:var(--track); border-radius:999px;
           overflow:hidden; box-shadow:inset 0 1px 2px rgba(0,0,0,.06); }
.c-fill { display:block; height:100%; border-radius:999px; transform-origin:left;
          background-image:linear-gradient(90deg,rgba(255,255,255,.35),transparent);
          animation:grow .7s cubic-bezier(.2,.8,.2,1) both; }
@keyframes grow { from{transform:scaleX(0)} to{transform:scaleX(1)} }
.c-mark { position:absolute; top:-3px; width:3px; height:20px; background:var(--ink);
          border-radius:2px; box-shadow:0 0 0 2px var(--card); }
.c-val { text-align:right; font-size:.82rem; font-weight:800; color:var(--accent) !important; }
.domain-title { font-weight:800; font-size:.82rem; color:var(--accent) !important; margin:10px 0 4px;
                text-transform:uppercase; letter-spacing:.08em; }
.domain-title small { color:var(--muted); font-weight:600; font-size:.7rem; letter-spacing:0; }
.stMainBlockContainer [class*="st-key-kartu_"] {
    background:var(--card) !important; border:1px solid var(--card-border) !important;
    border-radius:18px !important; box-shadow:var(--shadow) !important; padding:16px !important;
}
.dom-head { display:flex; align-items:center; gap:10px; margin:2px 0 10px; }
.dom-ico { width:32px; height:32px; border-radius:10px; background:var(--accent-soft);
           display:grid; place-items:center; font-size:16px; flex:none; }
.dom-head b { font-size:.92rem; font-weight:800; }
.dom-head small { display:block; color:var(--muted); font-size:.7rem; }
.cara { font-size:.8rem; color:var(--muted); line-height:1.6; }
.cara ol { margin:0; padding-left:18px; }

/* Poppins untuk semua elemen buatan kita + label widget */
.custom-nav, .custom-nav *, .glass, .glass *, .dom-head, .dom-head *,
.result-card, .result-card *, .chart-card, .chart-card *, .bar-row, .bar-row *,
.c-row, .c-row *, .cm-grid, .cm-grid *, .detail-card, .detail-card *,
.stMainBlockContainer label, .stMainBlockContainer label p, .stMainBlockContainer input,
.stMainBlockContainer [role="group"], .stMainBlockContainer [role="group"] *,
.stMainBlockContainer button[kind="primary"], .stMainBlockContainer button[kind="secondary"] {
    font-family:'Poppins', sans-serif !important;
}
.c-row.hi .c-label { color:var(--accent) !important; font-weight:800; }
.c-row.hi .c-track { box-shadow:0 0 0 2px var(--accent); }
.cm-cell.hi { outline:3px solid var(--accent); outline-offset:2px; }
.hi-badge { background:var(--accent-soft); color:var(--accent); border-radius:6px; padding:1px 6px;
            font-size:.68rem; font-weight:800; margin-left:6px; white-space:nowrap; }
.legend { display:flex; gap:10px; font-size:.76rem; color:var(--muted); margin-bottom:12px; flex-wrap:wrap; }
.legend span { background:var(--track); border-radius:999px; padding:5px 11px; }
.legend i { display:inline-block; width:10px; height:10px; border-radius:3px; margin-right:6px; }
.cm-grid { display:grid; grid-template-columns:100px repeat(3,1fr); gap:7px; }
.cm-head { font-size:.76rem; font-weight:700; color:var(--muted); padding:6px; text-align:center; }
.cm-cell { padding:14px 6px; text-align:center; border-radius:12px; font-weight:800; font-size:.95rem;
           box-shadow:inset 0 1px 0 rgba(255,255,255,.25); }
.detail-card { border-left:5px solid var(--cls);
               background:linear-gradient(120deg, color-mix(in srgb,var(--cls) 8%, transparent), var(--card)); }
.detail-head { font-weight:800; font-size:1.1rem; color:var(--ink); margin-bottom:12px; letter-spacing:-.02em; }
.detail-grid { display:grid; grid-template-columns:repeat(4,1fr); gap:10px; }
.detail-grid > div { background:var(--track); border-radius:14px; padding:12px; text-align:center; }
.detail-grid span { display:block; font-size:.72rem; color:var(--muted); }
.detail-grid b { font-size:1.1rem; }
.detail-advice { margin:14px 0 0; font-size:.9rem; }

/* tombol */
button[kind="primary"] { border-radius:999px !important; font-weight:800 !important;
  background:linear-gradient(90deg,var(--accent),var(--accent2)) !important; color:white !important;
  border:none !important; box-shadow:0 12px 28px rgba(79,70,229,.32) !important; }
.stMainBlockContainer button[kind="primary"], .stMainBlockContainer button[kind="primary"] * { color:#ffffff !important; }
button[kind="secondary"] { border-radius:14px !important; font-weight:700 !important;
  background:var(--card) !important; color:var(--ink) !important;
  border:1px solid var(--card-border) !important; box-shadow:var(--shadow) !important;
  transition:transform .2s ease, border-color .2s ease; }
button[kind="secondary"]:hover { transform:translateY(-2px); border-color:var(--accent) !important; }
"""

st.markdown("<style>" + CSS + "</style>", unsafe_allow_html=True)

# --------------------------------------------------------------------- navbar
st.markdown(
    """
    <div class="custom-nav">
      <div class="nav-center">
        <div class="nav-brand"><span class="nav-logo">🧠</span><span>Skrining Stres Pelajar</span><small>• BPNN 3b</small></div>
        <div class="nav-links">
          <a href="#beranda">Beranda</a>
          <a href="#skrining" class="active">Skrining</a>
          <a href="#model">Model</a>
          <a href="#tentang">Tentang</a>
        </div>
      </div>
      <a href="#mode-gelap" class="nav-btn mode-gelap-btn" title="Ganti ke mode gelap">☾</a>
      <a href="#mode-terang" class="nav-btn mode-terang-btn" title="Ganti ke mode terang">☀</a>
    </div>
    <div id="mode-gelap" class="hash-target"></div>
    <div id="mode-terang" class="hash-target"></div>
    """,
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------- hero
st.markdown('<div id="beranda"></div>', unsafe_allow_html=True)
st.markdown(
    """
    <div class="glass hero">
      <div class="hero-eyebrow">Project 3 • Data Sains • BPNN</div>
      <h1>Skrining Tingkat Stres Pelajar</h1>
      <p>Isi 20 faktor yang dialami, lalu biarkan <b>Backpropagation Neural Network</b> memberi gambaran awal tingkat stres Anda.</p>
      <span class="badge">20 fitur • 5 domain</span>
      <span class="badge">Arsitektur 20–32–16–8–3</span>
      <span class="badge">ReLU • Softmax • Adam</span>
      <div class="stat-row">
        <div class="stat"><b>1.100</b><span>data latih + uji</span></div>
        <div class="stat"><b>20</b><span>faktor input</span></div>
        <div class="stat"><b>90,5%</b><span>akurasi data uji</span></div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="glass disclaimer" id="tentang">
      <b>⚠️ Disclaimer etis.</b> Hasil ini adalah <b>skrining awal</b> berbasis pola data survei,
      <b>bukan diagnosis medis maupun psikologis</b>. Tidak menggantikan konsultasi dengan psikolog
      atau tenaga profesional. Data yang Anda masukkan tidak disimpan.
    </div>
    """,
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------- input
CLASS_INFO = {
    0: ("Stres Rendah / Tidak Ada", "#22c55e",
        "Pola jawaban Anda cenderung sepadan dengan kelas stres rendah. Tetap jaga kebiasaan belajar dan istirahat yang sehat."),
    1: ("Stres Sedang", "#f59e0b",
        "Ada indikasi tekanan sedang. Pertimbangkan manajemen waktu, istirahat cukup, dan berbicara dengan orang yang dipercaya."),
    2: ("Stres Tinggi", "#ef4444",
        "Indikasi stres tinggi. Sangat disarankan berkonsultasi dengan konselor, guru, atau tenaga kesehatan mental."),
}

# (nama, label, min, max, default, tipe widget, deskripsi)
META = [
    ("anxiety_level", "Tingkat kecemasan", 0, 21, 10, "slider", "0 = tidak cemas, 21 = sangat tinggi"),
    ("self_esteem", "Harga diri", 0, 30, 15, "slider", "0 = sangat rendah, 30 = sangat tinggi"),
    ("mental_health_history", "Riwayat kesehatan mental", 0, 1, 0, "select", "0 = tidak ada, 1 = ada riwayat"),
    ("depression", "Gejala depresi", 0, 27, 12, "slider", "0 = minimal, 27 = gejala berat"),
    ("headache", "Sakit kepala", 0, 5, 2, "slider", "Skala 0–5"),
    ("blood_pressure", "Tekanan darah (kategori)", 1, 3, 1, "select", "Kategori 1–3 sesuai dataset"),
    ("sleep_quality", "Kualitas tidur", 0, 5, 2, "slider", "Skala 0–5 (arah mengikuti dataset)"),
    ("breathing_problem", "Gangguan pernapasan", 0, 5, 2, "slider", "Skala 0–5"),
    ("noise_level", "Tingkat kebisingan", 0, 5, 2, "slider", "Skala 0–5"),
    ("living_conditions", "Kondisi tempat tinggal", 0, 5, 3, "slider", "Skala 0–5"),
    ("safety", "Rasa aman lingkungan", 0, 5, 3, "slider", "Skala 0–5"),
    ("basic_needs", "Kecukupan kebutuhan dasar", 0, 5, 3, "slider", "Skala 0–5"),
    ("academic_performance", "Kinerja akademik", 0, 5, 3, "slider", "Skala 0–5"),
    ("study_load", "Beban belajar", 0, 5, 3, "slider", "Skala 0–5"),
    ("teacher_student_relationship", "Hubungan dosen/guru–pelajar", 0, 5, 3, "slider", "Skala 0–5"),
    ("future_career_concerns", "Kekhawatiran karier", 0, 5, 3, "slider", "Skala 0–5"),
    ("social_support", "Dukungan sosial", 0, 3, 2, "slider", "Skala 0–3"),
    ("peer_pressure", "Tekanan teman sebaya", 0, 5, 2, "slider", "Skala 0–5"),
    ("extracurricular_activities", "Kegiatan ekstrakurikuler", 0, 5, 3, "slider", "Skala 0–5"),
    ("bullying", "Pengalaman perundungan", 0, 5, 2, "slider", "Skala 0–5"),
]

DOMAINS = [
    ("Psikologis", META[0:4]),
    ("Fisiologis", META[4:8]),
    ("Lingkungan", META[8:12]),
    ("Akademik", META[12:16]),
    ("Sosial", META[16:20]),
]

st.markdown('<div id="skrining"></div>', unsafe_allow_html=True)
st.subheader("Formulir Skrining")
st.caption("Nilai dibatasi sesuai rentang pada data dictionary. Pilih skenario cepat di bawah untuk demonstrasi.")

IKON_DOMAIN = {
    "Psikologis": "🧠", "Fisiologis": "🫀", "Lingkungan": "🏠",
    "Akademik": "📚", "Sosial": "🤝",
}

SINGKAT = {
    "Tingkat kecemasan": "Kecemasan",
    "Riwayat kesehatan mental": "Riwayat mental",
    "Gejala depresi": "Depresi",
    "Tekanan darah (kategori)": "Tekanan darah",
    "Gangguan pernapasan": "Gangguan napas",
    "Tingkat kebisingan": "Kebisingan",
    "Kondisi tempat tinggal": "Tempat tinggal",
    "Rasa aman lingkungan": "Rasa aman",
    "Kecukupan kebutuhan dasar": "Kebutuhan dasar",
    "Hubungan dosen/guru–pelajar": "Hubungan dosen",
    "Kekhawatiran karier": "Karier",
    "Tekanan teman sebaya": "Tekanan teman",
    "Kegiatan ekstrakurikuler": "Ekstrakurikuler",
    "Pengalaman perundungan": "Perundungan",
}

values = {}


def kartu_domain(kolom, domain, items):
    with kolom:
        with st.container(border=True, key=f"kartu_{domain}"):
            st.markdown(
                f'<div class="dom-head"><span class="dom-ico">{IKON_DOMAIN[domain]}</span>'
                f'<div><b>{domain}</b><small>{len(items)} faktor</small></div></div>',
                unsafe_allow_html=True,
            )
            for name, label, lo, hi, default, kind, desc in items:
                if kind == "select":
                    values[name] = int(
                        st.selectbox(
                            SINGKAT.get(label, label), options=list(range(lo, hi + 1)),
                            index=default - lo, key=f"in_{name}", help=f"{name} — {desc}",
                        )
                    )
                else:
                    values[name] = int(
                        st.slider(
                            SINGKAT.get(label, label), min_value=lo, max_value=hi, value=default,
                            step=1, key=f"in_{name}", help=f"{name} — {desc}",
                        )
                    )


baris1 = st.columns(3, gap="medium")
baris2 = st.columns(3, gap="medium")
for kolom, (domain, items) in zip(baris1, DOMAINS[:3]):
    kartu_domain(kolom, domain, items)
for kolom, (domain, items) in zip(baris2[:2], DOMAINS[3:]):
    kartu_domain(kolom, domain, items)
with baris2[2]:
    with st.container(border=True, key="kartu_cara"):
        st.markdown(
            """
            <div class="dom-head"><span class="dom-ico">📌</span><div><b>Cara pakai</b><small>3 langkah</small></div></div>
            <div class="cara">
              <ol>
                <li>Isi atau sesuaikan 20 nilai pada lima kartu di atas.</li>
                <li>Klik <b>Jalankan skrining</b>.</li>
                <li>Lihat kelas, probabilitas, lalu klik kelas untuk penjelasannya.</li>
              </ol>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.markdown("---")
run = st.button("Jalankan Skrining", type="primary", use_container_width=True)

if run:
    raw = pd.DataFrame([[values[n] for n in FEATURES]], columns=FEATURES)
    X_scaled = pd.DataFrame(scaler.transform(raw), columns=FEATURES)
    proba_arr = model.predict_proba(X_scaled)[0]
    st.session_state.proba = [float(p) for p in proba_arr]
    st.session_state.last_pred = int(np.argmax(proba_arr))
    st.session_state.last_values = dict(values)
    st.session_state.selected_class = st.session_state.last_pred

proba = st.session_state.proba
if proba is not None:
    pred = st.session_state.last_pred
    vals = st.session_state.last_values
    label, color, advice = CLASS_INFO[pred]

    pct = proba[pred] * 100
    st.markdown(
        f"""
        <div class="result-card" style="--result:{color}; --pct:{pct:.1f}">
            <div class="result-top">
                <span class="result-icon">✨</span>
                <span class="cap">Hasil skrining awal</span>
            </div>
            <div class="cls">{label}</div>
            <div class="result-main">
                <div class="conf">Keyakinan model &nbsp;•&nbsp; Kelas {pred}<br>
                     <span style="opacity:.8;font-size:.85rem">Bukan diagnosis — gunakan sebagai refleksi awal.</span></div>
                <div class="conf-ring"><div class="conf-inner">{pct:.0f}%</div></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("**Distribusi probabilitas ketiga kelas**")
    bars = ""
    for i, p in enumerate(proba):
        nm, clr, _ = CLASS_INFO[i]
        bars += (
            f'<div class="bar-row"><span class="lbl">Kelas {i} — {nm}</span>'
            f'<span class="track"><span class="fill" style="width:{p*100:.1f}%;background:{clr}"></span></span>'
            f'<span class="pct">{p*100:.1f}%</span></div>'
        )
    st.markdown(bars, unsafe_allow_html=True)

    st.markdown("**Faktor dengan nilai paling menonjol**")
    top = sorted(
        [(m[0], float(vals[m[0]]) / max(m[3] - m[2], 1)) for m in META],
        key=lambda x: x[1], reverse=True,
    )[:5]
    st.markdown(
        "".join(f'<span class="tag">{n} = {vals[n]}</span>' for n, _ in top),
        unsafe_allow_html=True,
    )
    st.markdown(f'<p class="note">{advice}</p>', unsafe_allow_html=True)
    st.caption("Catatan: ringkasan faktor bersifat deskriptif berdasarkan nilai input, bukan penjelasan kausal model.")

    # -- probabilitas interaktif: klik kelas untuk penjelasannya --
    st.markdown("**🔍 Klik kelas untuk melihat penjelasannya**")
    emojis = ["🟢", "🟠", "🔴"]
    for i, col in enumerate(st.columns(3)):
        with col:
            if st.button(
                f"{emojis[i]} Kelas {i} — {proba[i]*100:.1f}%",
                key=f"prob_{i}", use_container_width=True,
            ):
                st.session_state.selected_class = i

    sel = st.session_state.selected_class
    if sel is not None:
        nm, clr, adv = CLASS_INFO[sel]
        prec, rec, f1 = [(0.914, 0.865, 0.889), (0.905, 0.931, 0.918), (0.895, 0.919, 0.907)][sel]
        beda = (
            ""
            if sel == pred
            else f'<p class="note">Kelas ini bukan hasil terprediksi. Prediksi Anda: Kelas {pred} — {CLASS_INFO[pred][0]}.</p>'
        )
        st.markdown(
            f"""
            <div class="glass detail-card" style="--cls:{clr}">
                <div class="detail-head">Kelas {sel} — {nm}</div>
                <div class="detail-grid">
                    <div><span>Probabilitas saat ini</span><b>{proba[sel]*100:.1f}%</b></div>
                    <div><span>Precision (Tabel 4.11)</span><b>{prec:.3f}</b></div>
                    <div><span>Recall (Tabel 4.11)</span><b>{rec:.3f}</b></div>
                    <div><span>F1-score (Tabel 4.11)</span><b>{f1:.3f}</b></div>
                </div>
                <p class="detail-advice">{adv}</p>
                {beda}
            </div>
            """,
            unsafe_allow_html=True,
        )

# --------------------------------------------------------------------- grafik
def _bar(label, value, vmax, color, text, sub="", highlight=False):
    pct = max(0.0, min(100.0, value / vmax * 100))
    kelas = " c-row hi" if highlight else " c-row"
    badge = '<span class="hi-badge">← Anda</span>' if highlight else ""
    return (
        f'<div class="{kelas}"><div class="c-label">{label}{badge}<small>{sub}</small></div>'
        f'<div class="c-track"><span class="c-fill" style="width:{pct:.1f}%;background:{color}"></span></div>'
        f'<div class="c-val">{text}</div></div>'
    )


def _compare_bar(label, you, mean, vmax, text_you, text_mean):
    py = max(0.0, min(100.0, you / vmax * 100))
    pm = max(0.0, min(100.0, mean / vmax * 100))
    return (
        f'<div class="c-row"><div class="c-label">{label}<small>rata-rata dataset: {text_mean}</small></div>'
        f'<div class="c-track"><span class="c-fill" style="width:{py:.1f}%;background:#8b5cf6"></span>'
        f'<span class="c-mark" style="left:{pm:.1f}%"></span></div>'
        f'<div class="c-val">{text_you}</div></div>'
    )


def _card(title, subtitle, body):
    return (
        f'<div class="glass chart-card"><div class="chart-title">{title}</div>'
        f'<div class="chart-sub">{subtitle}</div>{body}</div>'
    )


with st.expander("📈 Profil Input Anda (live) — klik untuk membuka", expanded=False):
    st.caption("Batang ungu = nilai Anda; garis hitam = rata-rata dataset. Berubah saat slider diganti.")
    live = (
        '<div class="legend"><span><i style="background:#8b5cf6"></i>Nilai input Anda</span>'
        '<span><i style="background:var(--ink)"></i>Rata-rata dataset</span></div>'
    )
    for domain, items in DOMAINS:
        live += f'<div class="domain-title">{domain}</div>'
        for name, label, lo, hi, default, kind, desc in items:
            v = float(values[name])
            m = MEANS[name]
            span = max(hi - lo, 1)
            live += _compare_bar(label, v, m, span, f"{v:g}", f"{m:.2f}")
    st.markdown(_card("Perbandingan input Anda dengan dataset", "20 fitur, dikelompokkan per domain.", live), unsafe_allow_html=True)

with st.expander("📊 Grafik Hasil Eksperimen — klik untuk membuka", expanded=False):
    st.caption("Ringkasan Bab IV laporan. Baris/kotak berlabel ← Anda mengikuti prediksi terakhir.")
    # 1. Distribusi target
    last = st.session_state.last_pred
    dist_data = [("Kelas 0 — Rendah", 373, "33,91%", "#22c55e"),
                 ("Kelas 1 — Sedang", 358, "32,55%", "#f59e0b"),
                 ("Kelas 2 — Tinggi", 369, "33,55%", "#ef4444")]
    body = "".join(
        _bar(nm, n, 400, clr, f"{n} ({pct})", highlight=(last == i))
        for i, (nm, n, pct, clr) in enumerate(dist_data)
    )
    st.markdown(_card(
        "Distribusi target stress_level",
        "1.100 data; sebaran kelas relatif seimbang (Tabel 4.2 / Gambar 4.1).",
        body,
    ), unsafe_allow_html=True)

    # 2. Akurasi validasi silang vs data uji (Tabel 4.6)
    akurasi = [
        ("Model 1 (20–10–3)", 0.872, 0.868),
        ("Model 2 (20–16–8–3)", 0.875, 0.882),
        ("Model 3 (20–32–16–8–3)", 0.877, 0.895),
        ("Model 3b (20–32–16–8–3)", 0.881, 0.905),
        ("Logistic Regression", 0.885, 0.891),
        ("Constant (baseline)", 0.340, 0.336),
    ]
    legend = ('<div class="legend"><span><i style="background:#8b5cf6"></i>Akurasi validasi silang</span>'
              '<span><i style="background:#ec4899"></i>Akurasi data uji</span></div>')
    body = legend + "".join(
        _bar(nm, cv, 1.0, "#8b5cf6", f"{cv*100:.1f}%", sub="validasi silang")
        + _bar("", te, 1.0, "#ec4899", f"{te*100:.1f}%", sub="data uji")
        for nm, cv, te in akurasi
    )
    st.markdown(_card(
        "Perbandingan akurasi lima konfigurasi",
        "Model 3b tertinggi: 88,1% validasi silang dan 90,5% pada data uji (Tabel 4.6).",
        body,
    ), unsafe_allow_html=True)

    # 3. Metrik Model 3b pada data uji (Tabel 4.12)
    metrik = [("AUC", 0.984), ("Accuracy", 0.905), ("Precision", 0.905),
              ("Recall", 0.905), ("F1-score", 0.904)]
    body = "".join(_bar(nm, v, 1.0, "#0ea5e9", f"{v*100:.1f}%") for nm, v in metrik)
    st.markdown(_card(
        "Metrik BPNN Model 3b pada data uji",
        "220 data uji; accuracy 0,905 dan F1-score 0,904 (Tabel 4.12).",
        body,
    ), unsafe_allow_html=True)

    # 4. Metrik per kelas (Tabel 4.11)
    per_kelas = [
        ("Kelas 0 — Rendah", 0.914, 0.865, 0.889),
        ("Kelas 1 — Sedang", 0.905, 0.931, 0.918),
        ("Kelas 2 — Tinggi", 0.895, 0.919, 0.907),
    ]
    legend = ('<div class="legend"><span><i style="background:#8b5cf6"></i>Precision</span>'
              '<span><i style="background:#ec4899"></i>Recall</span>'
              '<span><i style="background:#0ea5e9"></i>F1-score</span></div>')
    body = legend + "".join(
        _bar(nm, p, 1.0, "#8b5cf6", f"{p:.3f}", sub="precision", highlight=(last == i))
        + _bar("", r, 1.0, "#ec4899", f"{r:.3f}", sub="recall", highlight=(last == i))
        + _bar("", f, 1.0, "#0ea5e9", f"{f:.3f}", sub="f1-score", highlight=(last == i))
        for i, (nm, p, r, f) in enumerate(per_kelas)
    )
    st.markdown(_card(
        "Kinerja per kelas — Model 3b",
        "Recall kelas 0 paling rendah (0,865); 199 dari 220 data uji diklasifikasikan benar (Tabel 4.11).",
        body,
    ), unsafe_allow_html=True)

    # 5. Confusion matrix (Tabel 4.9 / Gambar 4.9)
    cm = [[64, 4, 6], [3, 67, 2], [3, 3, 68]]
    cells = '<div class="cm-head"></div>' + "".join(
        f'<div class="cm-head">Prediksi {j}</div>' for j in range(3)
    )
    for i, row in enumerate(cm):
        cells += f'<div class="cm-head">Aktual {i}</div>'
        for j, v in enumerate(row):
            warna = "#22c55e" if i == j else "#ef4444"
            alpha = int(18 + 74 * v / 68)
            teks = "#ffffff" if v >= 30 else "var(--ink)"
            hi = " hi" if last is not None and i == j == last else ""
            cells += (
                f'<div class="cm-cell{hi}" style="background:color-mix(in srgb, {warna} {alpha}%, transparent);'
                f'color:{teks}">{v}</div>'
            )
    st.markdown(_card(
        "Confusion Matrix — Model 3b (data uji)",
        "Baris = kelas aktual, kolom = kelas prediksi. 199/220 benar; 21 kesalahan.",
        f'<div class="cm-grid">{cells}</div>',
    ), unsafe_allow_html=True)

# --------------------------------------------------------------------- model info
with st.expander("ℹ️ Informasi Model (klik untuk membuka)", expanded=False):
    st.markdown('<div id="model"></div>', unsafe_allow_html=True)
    st.markdown(
        """
        | Item | Nilai |
        |---|---|
        | Metode | Backpropagation Neural Network |
        | Model terbaik | Model 3b |
        | Arsitektur | 20 – 32 – 16 – 8 – 3 |
        | Aktivasi hidden | ReLU |
        | Aktivasi output | Softmax |
        | Optimizer | Adam |
        | Alpha | 0,01 |
        | Parameter terlatih | 1.363 |
        | Akurasi validasi silang | 88,1% |
        | Akurasi data uji | 90,5% |
        | Dataset | 1.100 baris, 20 fitur |
        | Normalisasi | MinMaxScaler [0, 1] |
        | Workflow pelatihan | `ipit.ows` (Orange3: 4 BPNN learner, Test and Score, Confusion Matrix, Python Script) |
        """,
        unsafe_allow_html=True,
    )

# --------------------------------------------------------------------- validasi
with st.expander("🧪 UJI-04 — Uji Validasi Input (opsional)", expanded=False):
    st.caption("Coba kosongkan input atau masukkan nilai di luar rentang untuk melihat pesan validasi.")
    c1, c2 = st.columns(2)
    with c1:
        u1 = st.number_input("anxiety_level (rentang 0–21)", value=None, step=1, key="uji_a")
    with c2:
        u2 = st.number_input("sleep_quality (rentang 0–5)", value=None, step=1, key="uji_s")
    if st.button("Cek validasi", key="uji_cek"):
        errors = []
        for nm, val, lo, hi in [("anxiety_level", u1, 0, 21), ("sleep_quality", u2, 0, 5)]:
            if val is None:
                errors.append(f"{nm} tidak boleh kosong.")
            elif not (lo <= float(val) <= hi):
                errors.append(f"{nm} harus antara {lo}–{hi} (diberikan {val}).")
        if errors:
            st.error("❌ Validasi gagal:\n- " + "\n- ".join(errors))
        else:
            st.success("✅ Semua input valid dan berada dalam rentang yang ditentukan.")

st.markdown("---")
st.caption("© Project 3 — Data Sains, Teknik Informatika UMRAH • Hasil bukan diagnosis medis.")
