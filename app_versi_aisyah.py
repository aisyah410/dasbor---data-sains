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

CSS = """
:root {
    --bg-a:#dff3ff; --bg-b:#ece9ff; --bg-c:#ffe6f0;
    --ink:#111827; --muted:#536179; --card:rgba(255,255,255,.76);
    --card-border:rgba(255,255,255,.95); --nav:rgba(255,255,255,.82);
    --shadow:0 18px 45px rgba(30,41,59,.14); --accent:#6d28d9; --accent-soft:#ede9fe;
    --track:rgba(15,23,42,.10);
}
html:has(#mode-gelap:target) {
    --bg-a:#020617; --bg-b:#1b1740; --bg-c:#111c33;
    --ink:#e8edf7; --muted:#9aa8c2; --card:rgba(13,20,38,.80);
    --card-border:rgba(148,163,184,.20); --nav:rgba(3,7,20,.86);
    --shadow:0 18px 45px rgba(0,0,0,.50); --accent:#b9a2ff; --accent-soft:#2a2250;
    --track:rgba(226,232,240,.12);
}

/* latar gradasi dinamis */
html, body, [data-testid="stApp"], [data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg, var(--bg-a), var(--bg-b), var(--bg-c)) !important;
    background-size: 320% 320% !important;
    background-attachment: fixed !important;
    animation: gradientShift 20s ease infinite;
    color: var(--ink) !important;
}
@keyframes gradientShift {
    0%   { background-position: 0% 50%; }
    50%  { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}
[data-testid="stHeader"] { display: none !important; }
.stMainBlockContainer { padding-top: 96px; padding-bottom: 4rem; max-width: 1180px; }
.stMainBlockContainer, .stMainBlockContainer * { color: var(--ink); }
.stMainBlockContainer .result-card, .stMainBlockContainer .result-card * { color: #ffffff !important; }
.stMainBlockContainer .badge, .stMainBlockContainer .tag { color: var(--accent) !important; }
.note { color: var(--muted) !important; }

/* navbar */
.custom-nav {
    position: fixed; top: 0; left: 0; right: 0; height: 66px; z-index: 1000;
    display: flex; align-items: center; gap: 6px; padding: 0 16px;
    background: var(--nav); backdrop-filter: blur(18px); -webkit-backdrop-filter: blur(18px);
    border-bottom: 1px solid var(--card-border); box-shadow: 0 6px 24px rgba(0,0,0,.07);
}
.nav-brand { display:flex; align-items:center; gap:7px; font-weight:800; font-size:.95rem; white-space:nowrap; }
.nav-brand small { font-weight:600; color:var(--muted); font-size:.68rem; }
.nav-links { display:flex; gap:2px; margin-left:14px; }
.nav-links a {
    color:var(--ink); text-decoration:none; font-weight:600; font-size:.83rem;
    padding:7px 9px; border-radius:999px; transition:.2s; white-space:nowrap;
}
.nav-links a:hover { background:var(--accent-soft); color:var(--accent); }
.hash-target { position:fixed; top:0; left:0; width:0; height:0; visibility:hidden; pointer-events:none; }
.nav-btn {
    margin-left:auto; cursor:pointer; user-select:none; white-space:nowrap;
    padding:8px 11px; border-radius:999px; font-weight:700; font-size:.76rem;
    background:var(--card); color:var(--ink); border:1px solid var(--card-border);
    box-shadow:var(--shadow); transition:.2s; text-decoration:none;
}
.nav-btn + .nav-btn { margin-left:6px; }
@media (max-width: 900px) {
    .nav-brand small { display:none; }
    .nav-links a { padding:7px 7px; font-size:.8rem; }
}
.nav-btn:hover { transform:translateY(-1px); border-color:var(--accent); }
html:has(#mode-gelap:target) .mode-gelap-btn { display:none; }
html:not(:has(#mode-gelap:target)) .mode-terang-btn { display:none; }
html:has(#gravity-mati:target) .grav-on-btn { display:none; }
html:not(:has(#gravity-mati:target)) .grav-off-btn { display:none; }

/* gravity blobs */
.gravity-blob {
    position: fixed; border-radius: 50%; filter: blur(70px); opacity: .42;
    pointer-events: none; z-index: 0;
}
.blob-1 { width:360px; height:360px; left:6%;  background:#7c3aed; animation: fall1 17s linear infinite; }
.blob-2 { width:300px; height:300px; left:42%; background:#ec4899; animation: fall2 23s linear infinite; }
.blob-3 { width:400px; height:400px; left:72%; background:#0ea5e9; animation: fall3 29s linear infinite; }
html:has(#gravity-mati:target) .gravity-blob {
    animation-play-state:paused !important; opacity:0 !important;
}
@keyframes fall1 {
    0%   { transform: translateY(-45vh) translateX(0) scale(1);   opacity: 0; }
    12%  { opacity: .42; }  88% { opacity: .42; }
    100% { transform: translateY(125vh) translateX(60px) scale(1.25); opacity: 0; }
}
@keyframes fall2 {
    0%   { transform: translateY(-50vh) translateX(0) scale(1.1); opacity: 0; }
    15%  { opacity: .38; }  85% { opacity: .38; }
    100% { transform: translateY(130vh) translateX(-70px) scale(.85); opacity: 0; }
}
@keyframes fall3 {
    0%   { transform: translateY(-40vh) translateX(0) scale(.9);  opacity: 0; }
    10%  { opacity: .35; }  90% { opacity: .35; }
    100% { transform: translateY(120vh) translateX(45px) scale(1.2); opacity: 0; }
}

/* kartu */
.glass {
    background: var(--card); border: 1px solid var(--card-border);
    border-radius: 20px; padding: 22px 26px; box-shadow: var(--shadow);
    backdrop-filter: blur(14px); -webkit-backdrop-filter: blur(14px); margin-bottom: 18px;
}
.hero h1 { font-size: 2.15rem; margin: 0 0 6px 0; font-weight: 850; letter-spacing:-.02em; }
.hero p { color: var(--muted) !important; margin: 0; font-size: 1rem; }
.badge {
    display:inline-block; padding:5px 12px; border-radius:999px; margin:12px 6px 0 0;
    background:var(--accent-soft); font-size:.78rem; font-weight:700;
}
.disclaimer { border-left:4px solid #f59e0b; }
.disclaimer b { color:#f59e0b !important; }
.result-card {
    border-radius:22px; padding:26px 30px; margin:8px 0 18px 0;
    background: linear-gradient(120deg, var(--result), color-mix(in srgb, var(--result) 55%, #111827));
    box-shadow: 0 18px 40px color-mix(in srgb, var(--result) 35%, transparent);
}
.result-card .cap { font-size:.8rem; text-transform:uppercase; letter-spacing:.14em; opacity:.85; }
.result-card .cls { font-size:2rem; font-weight:850; margin:6px 0; }
.result-card .conf { font-size:.95rem; opacity:.92; }
.bar-row { display:flex; align-items:center; gap:10px; margin:9px 0; font-size:.86rem; }
.bar-row .lbl { width:210px; font-weight:600; }
.bar-row .track { flex:1; height:11px; border-radius:999px; background:var(--track); overflow:hidden; }
.bar-row .fill { height:100%; border-radius:999px; display:block; }
.bar-row .pct { width:52px; text-align:right; font-weight:700; }
.tag { display:inline-block; background:var(--accent-soft); border-radius:8px; padding:3px 9px;
       font-size:.76rem; font-weight:700; margin:2px 3px 2px 0; }
button[kind="primary"] {
    border-radius:999px !important; font-weight:800 !important;
    background:linear-gradient(90deg,#7c3aed,#db2777) !important; color:white !important;
    border:none !important; box-shadow:0 10px 24px rgba(124,58,237,.30) !important;
}
"""

st.markdown("<style>" + CSS + "</style>", unsafe_allow_html=True)

# --------------------------------------------------------------------- navbar
st.markdown(
    """
    <div class="custom-nav">
      <div class="nav-brand">🧠 <span>Skrining Stres Pelajar</span><small>• BPNN 3b</small></div>
      <div class="nav-links">
        <a href="#beranda">Beranda</a>
        <a href="#skrining">Skrining</a>
        <a href="#model">Model</a>
        <a href="#tentang">Tentang</a>
      </div>
      <a href="#mode-gelap" class="nav-btn mode-gelap-btn" title="Ganti ke mode gelap">🌙 Gelap</a>
      <a href="#mode-terang" class="nav-btn mode-terang-btn" title="Ganti ke mode terang">☀️ Terang</a>
      <a href="#gravity-mati" class="nav-btn grav-on-btn" title="Matikan gravity">🪐 Gravity: ON</a>
      <a href="#gravity-hidup" class="nav-btn grav-off-btn" title="Aktifkan gravity">🪐 Gravity: OFF</a>
    </div>
    <div id="mode-gelap" class="hash-target"></div>
    <div id="mode-terang" class="hash-target"></div>
    <div id="gravity-mati" class="hash-target"></div>
    <div id="gravity-hidup" class="hash-target"></div>
    <div class="gravity-blob blob-1"></div>
    <div class="gravity-blob blob-2"></div>
    <div class="gravity-blob blob-3"></div>
    """,
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------- hero
st.markdown('<div id="beranda"></div>', unsafe_allow_html=True)
st.markdown(
    """
    <div class="glass hero">
      <h1>🧠 Skrining Tingkat Stres Pelajar</h1>
      <p>Isi 20 faktor yang dialami, lalu biarkan <b>Backpropagation Neural Network</b> memberi gambaran awal tingkat stres Anda.</p>
      <span class="badge">20 fitur • 5 domain</span>
      <span class="badge">Arsitektur 20–32–16–8–3</span>
      <span class="badge">ReLU • Softmax • Adam</span>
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
st.subheader("📝 Formulir Skrining — 20 Faktor")
tabs = st.tabs([d[0] for d in DOMAINS])
values = {}
for tab, (domain, items) in zip(tabs, DOMAINS):
    with tab:
        for name, label, lo, hi, default, kind, desc in items:
            if kind == "select":
                values[name] = int(
                    st.selectbox(
                        f"{label} ({name})", options=list(range(lo, hi + 1)),
                        index=default - lo, key=f"in_{name}", help=desc,
                    )
                )
            else:
                values[name] = int(
                    st.slider(
                        f"{label} ({name})", min_value=lo, max_value=hi, value=default,
                        step=1, key=f"in_{name}", help=desc,
                    )
                )

st.markdown("---")
run = st.button("🔮 Jalankan Skrining", type="primary", width="stretch")

if run:
    # Input formulir masih dalam skala asli -> normalisasi sekali dengan scaler.pkl.
    raw = pd.DataFrame([[values[n] for n in FEATURES]], columns=FEATURES)
    scaled = pd.DataFrame(scaler.transform(raw), columns=FEATURES)
    proba = model.predict_proba(scaled)[0]
    pred = int(np.argmax(proba))
    label, color, advice = CLASS_INFO[pred]

    st.markdown(
        f"""
        <div class="result-card" style="--result:{color}">
            <div class="cap">Hasil skrining awal</div>
            <div class="cls">{label}</div>
            <div class="conf">Keyakinan model: <b>{proba[pred]*100:.1f}%</b> &nbsp;•&nbsp; Kelas {pred}</div>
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
        [(m[0], float(values[m[0]]) / max(m[3] - m[2], 1)) for m in META],
        key=lambda x: x[1], reverse=True,
    )[:5]
    st.markdown(
        "".join(f'<span class="tag">{n} = {values[n]}</span>' for n, _ in top),
        unsafe_allow_html=True,
    )
    st.markdown(f'<p class="note">{advice}</p>', unsafe_allow_html=True)
    st.caption("Catatan: ringkasan faktor bersifat deskriptif berdasarkan nilai input, bukan penjelasan kausal model.")

# --------------------------------------------------------------------- model info
st.markdown('<div id="model"></div>', unsafe_allow_html=True)
with st.expander("ℹ️ Informasi Model (klik untuk membuka)", expanded=False):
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
        | Akurasi validasi silang | 88,1% (eksperimen Orange di laporan) |
        | Akurasi data uji | 89,1% (artefak yang dipakai app; Orange: 90,5%) |
        | Dataset | 1.100 baris, 20 fitur |
        | Normalisasi | MinMaxScaler [0, 1] (fit pada 880 data latih) |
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
