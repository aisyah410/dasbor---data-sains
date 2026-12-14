# -*- coding: utf-8 -*-
"""
Aplikasi skrining tingkat stres pelajar — BPNN Model 3b (20-32-16-8-3).
Project 3 / Data Sains / Teknik Informatika UMRAH.

Versi tampilan: dashboard presentasi. Logika prediksi identik dengan model yang
dikirim Aisyah: 20 fitur -> MinMaxScaler -> MLPClassifier -> 3 kelas.
"""

import json
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Skrining stres pelajar | BPNN",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE = Path(__file__).resolve().parent
FEATURES = json.loads((BASE / "feature_names.json").read_text(encoding="utf-8"))
CONTOH = {
    int(k): v
    for k, v in json.loads((BASE / "contoh_skenario.json").read_text(encoding="utf-8")).items()
}
STAT = json.loads((BASE / "statistik_dataset.json").read_text(encoding="utf-8"))


@st.cache_resource(show_spinner=False)
def muat_model():
    scaler = joblib.load(BASE / "scaler.pkl")
    model = joblib.load(BASE / "model_3b.pkl")
    return scaler, model


scaler, model = muat_model()

# CSS kecil untuk dekorasi latar dan kartu judul. Tema utama ada di .streamlit/config.toml.
st.html(
    """
    <style>
      [data-testid="stAppViewContainer"] {
        background: linear-gradient(180deg, #f9fbff 0%, #eef3fb 55%, #f8fafc 100%);
      }
      [data-testid="stMainBlockContainer"], [data-testid="stMain"] {
        background: transparent !important;
      }
      .st-key-hero {
        background: linear-gradient(120deg, #0f172a 0%, #1e3a8a 58%, #2563eb 100%);
        border-radius: 18px;
        padding: 1.5rem 1.8rem;
        box-shadow: 0 14px 32px rgba(15, 23, 42, 0.20);
        margin-bottom: 1.2rem;
      }
      .st-key-hero h1 { font-size: 2rem !important; }
      [class*="st-key-domain-"] h4 { font-size: 1rem !important; }
      .st-key-hero * { color: #ffffff !important; }
      .st-key-hero .st-badge { background: rgba(255, 255, 255, 0.18) !important; }
      .st-key-hero .stMarkdownBadge {
        background: rgba(255, 255, 255, 0.20) !important;
        color: #ffffff !important;
        border: 1px solid rgba(255, 255, 255, 0.35);
      }
    </style>
    """
)

CLASS_INFO = {
    0: (
        "Stres rendah / tidak ada",
        "#16A34A",
        "Pola jawaban Anda sepadan dengan kelas stres rendah. Pertahankan kebiasaan belajar dan istirahat yang sehat.",
    ),
    1: (
        "Stres sedang",
        "#F59E0B",
        "Ada indikasi tekanan sedang. Pertimbangkan manajemen waktu, istirahat cukup, dan berbicara dengan orang yang dipercaya.",
    ),
    2: (
        "Stres tinggi",
        "#DC2626",
        "Indikasi stres tinggi. Sangat disarankan berkonsultasi dengan konselor, guru, atau tenaga kesehatan mental.",
    ),
}

# (nama fitur, label pendek, batas bawah, batas atas, nilai awal, tipe widget, bantuan)
META = [
    ("anxiety_level", "Kecemasan", 0, 21, 10, "slider", "0 = tidak cemas, 21 = sangat tinggi"),
    ("self_esteem", "Harga diri", 0, 30, 15, "slider", "0 = sangat rendah, 30 = sangat tinggi"),
    ("mental_health_history", "Riwayat mental", 0, 1, 0, "select", "0 = tidak ada, 1 = ada riwayat"),
    ("depression", "Gejala depresi", 0, 27, 12, "slider", "0 = minimal, 27 = gejala berat"),
    ("headache", "Sakit kepala", 0, 5, 2, "slider", "Skala 0–5"),
    ("blood_pressure", "Tekanan darah", 1, 3, 1, "select", "Kategori 1–3 pada dataset"),
    ("sleep_quality", "Kualitas tidur", 0, 5, 2, "slider", "Skala 0–5 (arah mengikuti dataset)"),
    ("breathing_problem", "Gangguan pernapasan", 0, 5, 2, "slider", "Skala 0–5"),
    ("noise_level", "Kebisingan", 0, 5, 2, "slider", "Skala 0–5"),
    ("living_conditions", "Tempat tinggal", 0, 5, 3, "slider", "Skala 0–5"),
    ("safety", "Rasa aman lingkungan", 0, 5, 3, "slider", "Skala 0–5"),
    ("basic_needs", "Kebutuhan dasar", 0, 5, 3, "slider", "Skala 0–5"),
    ("academic_performance", "Kinerja akademik", 0, 5, 3, "slider", "Skala 0–5"),
    ("study_load", "Beban belajar", 0, 5, 3, "slider", "Skala 0–5"),
    ("teacher_student_relationship", "Hubungan guru–pelajar", 0, 5, 3, "slider", "Skala 0–5"),
    ("future_career_concerns", "Kekhawatiran karier", 0, 5, 3, "slider", "Skala 0–5"),
    ("social_support", "Dukungan sosial", 0, 3, 2, "slider", "Skala 0–3"),
    ("peer_pressure", "Tekanan sebaya", 0, 5, 2, "slider", "Skala 0–5"),
    ("extracurricular_activities", "Ekstrakurikuler", 0, 5, 3, "slider", "Skala 0–5"),
    ("bullying", "Perundungan", 0, 5, 2, "slider", "Skala 0–5"),
]

# Penjelasan tiap faktor: (arti singkat, arah). Arah: "risiko" = makin ke kanan makin parah,
# "protektif" = makin ke kanan makin baik, "kategori" = bukan skala baik-buruk.
PENJELASAN = {
    "anxiety_level": ("Rasa cemas, gelisah, atau khawatir berlebihan dan sulit rileks.", "risiko"),
    "self_esteem": ("Seberapa percaya diri dan menghargai diri sendiri.", "protektif"),
    "mental_health_history": ("Pernah mengalami atau didiagnosis gangguan kesehatan mental? 0 = tidak, 1 = ya.", "kategori"),
    "depression": ("Rasa sedih berkepanjangan, hilang minat, mudah lelah, putus asa.", "risiko"),
    "headache": ("Seberapa sering dan seberapa parah sakit kepala yang dialami.", "risiko"),
    "blood_pressure": ("Kategori tekanan darah: 1 = rendah, 2 = normal, 3 = tinggi.", "kategori"),
    "sleep_quality": ("Seberapa cukup dan nyenyak tidur sehari-hari.", "protektif"),
    "breathing_problem": ("Sesak napas atau napas pendek yang mengganggu aktivitas.", "risiko"),
    "noise_level": ("Seberapa bising tempat tinggal atau tempat belajar (kendaraan, tetangga, keramaian) sampai mengganggu konsentrasi dan istirahat.", "risiko"),
    "living_conditions": ("Kelayakan tempat tinggal: bersih, nyaman, cukup ruang, dan fasilitas memadai.", "protektif"),
    "safety": ("Rasa aman di rumah dan lingkungan sekitar.", "protektif"),
    "basic_needs": ("Terpenuhinya kebutuhan dasar: makan, pakaian, tempat tinggal, perlengkapan sekolah.", "protektif"),
    "academic_performance": ("Seberapa baik nilai dan prestasi belajar menurut penilaian sendiri.", "protektif"),
    "study_load": ("Banyaknya tugas, PR, ujian, dan jam belajar yang harus dijalani.", "risiko"),
    "teacher_student_relationship": ("Kedekatan dan dukungan dari guru terhadap pelajar.", "protektif"),
    "future_career_concerns": ("Kekhawatiran tentang masa depan, kelanjutan studi, dan pekerjaan.", "risiko"),
    "social_support": ("Dukungan dari keluarga, teman, atau orang dekat saat butuh bantuan.", "protektif"),
    "peer_pressure": ("Tekanan dari teman sebaya untuk ikut atau menyesuaikan diri.", "risiko"),
    "extracurricular_activities": ("Banyaknya kegiatan di luar pelajaran (organisasi, olahraga, klub). Pada dataset, nilai tinggi cenderung beriringan dengan stres lebih tinggi (beban tambahan).", "risiko"),
    "bullying": ("Seberapa sering mengalami perundungan (diejek, dikucilkan, diganggu).", "risiko"),
}
ARAH_TEKS = {
    "risiko": ":red[Makin ke kanan = makin parah]",
    "protektif": ":green[Makin ke kanan = makin baik] (kiri = makin parah)",
    "kategori": ":gray[Pilih kategori, bukan skala baik–buruk]",
}

DOMAINS = [
    ("Psikologi", ":material/psychology:", META[0:4]),
    ("Fisiologis", ":material/monitor_heart:", META[4:8]),
    ("Lingkungan", ":material/domain:", META[8:12]),
    ("Akademik", ":material/school:", META[12:16]),
    ("Sosial", ":material/groups:", META[16:20]),
]

# Nilai awal disimpan sekali di Session State agar tombol preset/Reset tidak
# menimpa nilai default widget (mencegah peringatan Streamlit).
for _nama, _label, _lo, _hi, _awal, _tipe, _bantuan in META:
    st.session_state.setdefault(f"in_{_nama}", _awal)


def terapkan_contoh(nama):
    for fitur, nilai in zip(FEATURES, CONTOH[nama]["nilai"]):
        st.session_state[f"in_{fitur}"] = int(nilai)
    st.session_state.pop("hasil", None)


def reset_input():
    for nama, _label, _lo, _hi, awal, _tipe, _bantuan in META:
        st.session_state[f"in_{nama}"] = awal
    st.session_state.pop("hasil", None)


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("Skrining stres", icon=":material/psychology:")
    st.caption("BPNN · Model 3b · 20 fitur")
    st.badge("Mode demonstrasi", icon=":material/play_arrow:", color="primary")

    st.subheader("Skenario cepat", icon=":material/dashboard:")
    st.caption("Muat contoh nilai dari dataset untuk keperluan presentasi.")
    preset = st.segmented_control(
        "Pilih kelas contoh",
        options=list(CONTOH.keys()),
        format_func=lambda k: {0: "Rendah", 1: "Sedang", 2: "Tinggi"}[k],
        key="preset",
        width="stretch",
    )
    with st.container(horizontal=True):
        if st.button("Muat", icon=":material/download:", width="stretch", key="muat"):
            terapkan_contoh(preset if preset is not None else 0)
            st.rerun()
        if st.button("Reset", icon=":material/restart_alt:", width="stretch", key="reset"):
            reset_input()
            st.rerun()

    st.subheader("Ringkasan model", icon=":material/analytics:")
    k1, k2 = st.columns(2, gap="small")
    k1.metric("Akurasi uji", "89,1%")
    k2.metric("F1 macro", "0,891")
    st.caption(
        "Arsitektur 20–32–16–8–3 · ReLU · Adam · alpha 0,01 · 1.363 parameter. "
        "Nilai 90,5% pada laporan berasal dari eksperimen Orange."
    )
    st.caption("© Project 3 — Data Sains, Teknik Informatika UMRAH")

# ---------------------------------------------------------------- hero
with st.container(key="hero"):
    st.title("Skrining tingkat stres pelajar", icon=":material/psychology:")
    st.caption(
        "Isi 20 faktor yang dialami, lalu biarkan jaringan saraf tiruan backpropagation "
        "memberi gambaran awal tingkat stres."
    )
    with st.container(horizontal=True):
        st.badge("20 faktor · 5 domain", icon=":material/tune:")
        st.badge("Arsitektur 20–32–16–8–3", icon=":material/account_tree:")
        st.badge("3 kelas output", icon=":material/category:")

kpi = st.columns(3, border=True)
kpi[0].metric("Fitur input", "20", help="20 fitur numerik dari StressLevelDataset.csv")
kpi[1].metric("Kelas target", "3", help="0 = rendah, 1 = sedang, 2 = tinggi")
kpi[2].metric("Akurasi uji", "89,1%", help="Artefak model yang dipakai aplikasi ini")

# ---------------------------------------------------------------- form input
st.header("Formulir skrining", icon=":material/edit_note:")
st.caption("Nilai dibatasi sesuai rentang pada data dictionary. Pilih skenario cepat di sidebar untuk demonstrasi.")

st.info(
    "**Cara membaca slider:** nilai dibaca dari kiri ke kanan. Pada faktor bertanda "
    ":red[makin ke kanan = makin parah] (mis. kebisingan, kecemasan), geser ke kanan jika kondisinya makin berat. "
    "Pada faktor bertanda :green[makin ke kanan = makin baik] (mis. kualitas tidur, dukungan sosial), "
    "geser ke kanan jika kondisinya makin baik.",
    icon=":material/info:",
)

values = {}


def tampil_domain(kolom, domain, icon, items):
    with kolom.container(height="stretch", key=f"domain-{domain}"):
        st.markdown(f"#### {icon} {domain}")
        st.caption(f"{len(items)} faktor")
        for nama, label, lo, hi, awal, tipe, bantuan in items:
            key = f"in_{nama}"
            if tipe == "select":
                values[nama] = int(
                    st.selectbox(label, options=list(range(lo, hi + 1)), key=key, help=bantuan)
                )
            else:
                values[nama] = int(
                    st.slider(label, min_value=lo, max_value=hi, step=1, key=key, help=bantuan)
                )
            arti, arah = PENJELASAN[nama]
            st.caption(f"{arti} {ARAH_TEKS[arah]}")


baris_pertama = st.columns(3, border=True, gap="medium")
for kolom, (domain, icon, items) in zip(baris_pertama, DOMAINS[:3]):
    tampil_domain(kolom, domain, icon, items)

baris_kedua = st.columns(3, border=True, gap="medium")
for kolom, (domain, icon, items) in zip(baris_kedua, DOMAINS[3:]):
    tampil_domain(kolom, domain, icon, items)

with baris_kedua[2].container(height="stretch", key="domain-cara"):
    st.markdown("#### :material/help: Cara pakai")
    st.caption(
        "1. Isi atau sesuaikan 20 nilai pada lima kartu di atas. "
        "2. Klik **Jalankan skrining**. "
        "3. Lihat kelas, keyakinan model, dan distribusi probabilitas."
    )
    st.badge("Contoh skenario tersedia di sidebar", icon=":material/dashboard:", color="primary")
    st.caption("Nilai dibatasi sesuai rentang data dictionary agar input tetap valid.")

with st.container(horizontal=True, vertical_alignment="bottom"):
    jalankan = st.button(
        "Jalankan skrining",
        type="primary",
        icon=":material/play_arrow:",
        key="jalankan",
    )
    st.caption("Hasil didasarkan pada input terakhir yang dijalankan.")

if jalankan:
    input_df = pd.DataFrame([[values[n] for n in FEATURES]], columns=FEATURES)
    input_skala = pd.DataFrame(scaler.transform(input_df), columns=FEATURES)
    proba = model.predict_proba(input_skala)[0]
    pred = int(np.argmax(proba))
    st.session_state["hasil"] = {
        "probabilitas": [float(x) for x in proba],
        "kelas": pred,
        "nilai": [values[n] for n in FEATURES],
    }

# ---------------------------------------------------------------- hasil
if "hasil" in st.session_state:
    hasil = st.session_state["hasil"]
    pred = hasil["kelas"]
    proba = np.array(hasil["probabilitas"])
    label, warna, saran = CLASS_INFO[pred]

    with st.container(border=True, key="kartu_hasil"):
        st.badge("Hasil skrining awal", icon=":material/insights:", color="primary")
        st.subheader(label)
        with st.container(horizontal=True, vertical_alignment="center"):
            st.metric("Keyakinan model", f"{proba[pred] * 100:.1f}%")
            st.caption(f"Kelas {pred} dari 0–2 · model BPNN 3b")
        df_proba = pd.DataFrame(
            {"Kelas": ["0 · Rendah", "1 · Sedang", "2 · Tinggi"], "Probabilitas": proba * 100}
        )
        grafik = (
            alt.Chart(df_proba)
            .mark_bar(cornerRadiusEnd=5)
            .encode(
                x=alt.X("Probabilitas:Q", scale=alt.Scale(domain=[0, 100]), title="Probabilitas (%)"),
                y=alt.Y("Kelas:N", sort=["0 · Rendah", "1 · Sedang", "2 · Tinggi"], title=None),
                color=alt.Color(
                    "Kelas:N",
                    scale=alt.Scale(
                        domain=["0 · Rendah", "1 · Sedang", "2 · Tinggi"],
                        range=["#16A34A", "#F59E0B", "#DC2626"],
                    ),
                    legend=None,
                ),
                tooltip=[alt.Tooltip("Kelas:N"), alt.Tooltip("Probabilitas:Q", format=".1f")],
            )
            .properties(height=140)
        )
        st.altair_chart(grafik, width="stretch", alt="Distribusi probabilitas tiga kelas stres")

    st.caption("Klik kelas untuk melihat kinerja model per kelas dari laporan:")
    with st.container(horizontal=True):
        for i, pendek in enumerate(["Rendah", "Sedang", "Tinggi"]):
            if st.button(f"Kelas {i} — {pendek}", key=f"lihat_kelas_{i}"):
                st.session_state["kelas_dipilih"] = i
    sel = st.session_state.get("kelas_dipilih", pred)
    met = STAT["metrik_per_kelas"][str(sel)]
    with st.container(border=True):
        st.badge(f"Kelas {sel} — {CLASS_INFO[sel][0]}", color="primary")
        m1, m2, m3 = st.columns(3)
        m1.metric("Precision", f"{met['precision']:.3f}")
        m2.metric("Recall", f"{met['recall']:.3f}")
        m3.metric("F1-score", f"{met['f1']:.3f}")
        st.caption(CLASS_INFO[sel][2])
        if sel != pred:
            st.caption(f"Kelas ini bukan hasil terprediksi. Prediksi Anda: {CLASS_INFO[pred][0]}.")

    if pred == 0:
        st.success(saran, icon=":material/check_circle:", title="Tindak lanjut")
    elif pred == 1:
        st.warning(saran, icon=":material/info:", title="Tindak lanjut")
    else:
        st.error(saran, icon=":material/warning:", title="Tindak lanjut")

    with st.container(horizontal=True):
        st.caption("Faktor dengan nilai relatif tinggi (deskriptif, bukan penjelasan kausal):")
        teratas = sorted(
            [(m[0], float(v) / max(m[3] - m[2], 1)) for m, v in zip(META, hasil["nilai"])],
            key=lambda x: x[1],
            reverse=True,
        )[:5]
        for nama, _ in teratas:
            st.badge(nama, icon=":material/trending_up:", color="gray")

    with st.expander("Lihat kembali 20 nilai input", icon=":material/table_chart:"):
        st.dataframe(
            pd.DataFrame({"Fitur": FEATURES, "Nilai": hasil["nilai"]}),
            hide_index=True,
            height=300,
        )
else:
    with st.container(border=True):
        st.info(
            "Belum ada hasil. Isi formulir di atas, lalu klik **Jalankan skrining**, "
            "atau muat salah satu skenario contoh dari sidebar.",
            icon=":material/info:",
        )

# ---------------------------------------------------------------- profil & eksperimen
with st.expander("Profil input dibanding rata-rata dataset", icon=":material/bar_chart:"):
    singkat = {m[0]: m[1] for m in META}
    profil = pd.DataFrame(
        {
            "Fitur": [singkat[f] for f in FEATURES],
            "Nilai Anda": [values[f] for f in FEATURES],
            "Rata-rata dataset": [STAT["means"][f] for f in FEATURES],
        }
    ).set_index("Fitur")
    st.caption("Perbandingan nilai input Anda dengan rata-rata 1.100 baris dataset.")
    st.bar_chart(profil, height=420, stack=False)

with st.expander("Ringkasan eksperimen dari laporan", icon=":material/analytics:"):
    st.caption("Angka di bawah ini berasal dari Bab IV laporan, bukan pengujian ulang aplikasi.")
    tabel = pd.DataFrame(STAT["perbandingan_model"]).rename(
        columns={"model": "Model", "cv": "Validasi silang", "uji": "Data uji"}
    )
    for kolom in ("Validasi silang", "Data uji"):
        tabel[kolom] = (tabel[kolom] * 100).round(1).astype(str) + "%"
    st.dataframe(tabel, hide_index=True)

    mk = STAT["metrik_model_3b"]
    mk1, mk2, mk3, mk4 = st.columns(4)
    mk1.metric("Accuracy", f"{mk['accuracy'] * 100:.1f}%")
    mk2.metric("Precision", f"{mk['precision'] * 100:.1f}%")
    mk3.metric("Recall", f"{mk['recall'] * 100:.1f}%")
    mk4.metric("AUC", f"{mk['auc'] * 100:.1f}%")

    st.caption("Confusion matrix Model 3b pada 220 data uji (baris = aktual, kolom = prediksi).")
    st.dataframe(
        pd.DataFrame(
            STAT["confusion_matrix"],
            index=["Aktual 0", "Aktual 1", "Aktual 2"],
            columns=["Prediksi 0", "Prediksi 1", "Prediksi 2"],
        )
    )

# ---------------------------------------------------------------- informasi
with st.expander("Spesifikasi model dan catatan metrik", icon=":material/info:"):
    st.markdown(
        """
        | Item | Nilai |
        |---|---|
        | Metode | Backpropagation Neural Network |
        | Model terbaik | Model 3b |
        | Arsitektur | 20 – 32 – 16 – 8 – 3 |
        | Aktivasi | ReLU (hidden), Softmax (output) |
        | Optimizer | Adam, learning rate 0,001 |
        | Alpha / epoch | 0,01 / 1.000 |
        | Parameter terlatih | 1.363 |
        | Akurasi data uji | 89,1% (artefak aplikasi) |
        | Akurasi laporan | 90,5% (Orange), validasi silang 88,1%, AUC 0,984 |
        | Normalisasi | MinMaxScaler [0, 1], fit pada 880 data latih |
        | Dataset | 1.100 baris, 20 fitur, 3 kelas |
        """
    )

st.caption(
    "Hasil ini adalah skrining awal berbasis pola data survei, bukan diagnosis medis maupun "
    "psikologis, dan tidak menggantikan konsultasi dengan tenaga profesional."
)
