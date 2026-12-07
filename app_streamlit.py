"""
app_streamlit.py
================
CardioCDSS — Pendamping Evaluasi Kesehatan Jantung & Konsultasi Dokter.

Dirancang dari sudut pandang pasien:
  - Langsung membuka halaman "Cek Risiko Saya" tanpa jargon teknis yang membingungkan
  - Berperan sebagai alat bantu memahami hasil pemeriksaan & menyiapkan diskusi dengan dokter
  - Grafik faktor pemicu dua arah (HTML/CSS presisi) yang bersih tanpa teks bertumpuk
  - Penjelasan kondisi ringkas & langsung ke inti, simulasi perbaikan, dan ringkasan siap cetak
  - Tetap menyediakan tab Data Medis & Akurasi Sistem AI untuk transparansi ilmiah

Jalankan dengan:
    streamlit run app_streamlit.py
"""

from datetime import datetime
import html
import json
import os
import random
import sys
from typing import Any, Dict, List, Optional, Tuple

import altair as alt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ── Path & Imports ────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
SRC_DIR     = os.path.join(BASE_DIR, "src")
DATA_DIR    = os.path.join(BASE_DIR, "data")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")
FIGURES_DIR = os.path.join(REPORTS_DIR, "figures")

if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from ml_core import ClinicalHeartFeatureEngineer, ENGINEERED_COLS, ZERO_IMPUTE_COLS
from predict import get_model_metadata, predict

# ── Konfigurasi Halaman ───────────────────────────────────────────────────────
st.set_page_config(
    page_title="CardioCDSS — Cek Risiko Jantung & Pendamping Konsultasi Dokter",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── CSS Kustom & Sistem Desain ────────────────────────────────────────────────
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@600;700;800&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

:root {
  --bg-cream: #FAF8F3;
  --surface: #FFFFFF;
  --border-soft: #E6E0D4;
  --ink-dark: #18221E;
  --ink-muted: #5A6760;
  --emerald: #0E8A5F;
  --emerald-dark: #0A6C4A;
  --emerald-soft: #E6F5EF;
  --gold: #C99712;
  --gold-soft: #FEF6E0;
  --crimson: #DC2626;
  --crimson-soft: #FDECEC;
}

.stApp {
  background-color: var(--bg-cream);
  background-image:
    radial-gradient(at 88% 6%, rgba(245, 198, 70, 0.11) 0px, transparent 40%),
    radial-gradient(at 10% 14%, rgba(14, 138, 95, 0.07) 0px, transparent 42%);
  font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
  color: var(--ink-dark);
}

.block-container {
  max-width: 1240px;
  padding-top: 1.0rem;
  padding-bottom: 2.8rem;
}

#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header[data-testid="stHeader"] {background: transparent;}

/* Kartu Widget Streamlit 1.57 (berbasis class st-key-card_*) */
div[class*="st-key-card_"] {
  background: var(--surface) !important;
  border: 1px solid var(--border-soft) !important;
  border-radius: 18px !important;
  padding: 1.05rem 1.2rem !important;
  box-shadow: 0 6px 20px rgba(24, 34, 30, 0.04) !important;
  margin-bottom: 0.25rem !important;
}

/* Top Navbar */
.top-navbar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 0.65rem;
  background: rgba(255, 255, 255, 0.92);
  backdrop-filter: blur(12px);
  border: 1px solid var(--border-soft);
  border-radius: 999px;
  padding: 0.55rem 1.2rem;
  margin-bottom: 1.0rem;
  box-shadow: 0 4px 18px rgba(24, 34, 30, 0.04);
}
.brand-wrap {
  display: flex;
  align-items: center;
  gap: 0.6rem;
}
.brand-icon {
  width: 34px;
  height: 34px;
  border-radius: 50%;
  background: linear-gradient(135deg, #0E8A5F, #13A874);
  color: #fff;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  font-size: 1rem;
  box-shadow: 0 3px 10px rgba(14, 138, 95, 0.25);
}
.brand-name {
  font-family: 'Playfair Display', Georgia, serif;
  font-weight: 700;
  font-size: 1.24rem;
  color: var(--ink-dark);
}
.brand-accent { color: var(--gold); }
.engine-pill {
  display: inline-flex;
  align-items: center;
  gap: 0.45rem;
  background: var(--emerald-soft);
  color: var(--emerald-dark);
  border: 1px solid #C6E9DC;
  border-radius: 999px;
  padding: 0.28rem 0.85rem;
  font-size: 0.76rem;
  font-weight: 600;
}
@keyframes pulse-dot {
  0%, 100% { transform: scale(1); opacity: 1; }
  50% { transform: scale(1.28); opacity: 0.65; }
}
.status-dot {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: #10B981;
  display: inline-block;
  animation: pulse-dot 2.2s infinite ease-in-out;
}

/* Tombol */
button[kind="primary"],
button[kind="secondary"] {
  border-radius: 999px !important;
  font-weight: 600 !important;
  font-size: 0.85rem !important;
  transition: all 0.18s ease !important;
}
button[kind="primary"] {
  background: linear-gradient(135deg, #0E8A5F, #10996B) !important;
  border: 1px solid #0E8A5F !important;
  color: #FFFFFF !important;
  box-shadow: 0 4px 14px rgba(14, 138, 95, 0.20) !important;
}
button[kind="primary"]:hover {
  background: linear-gradient(135deg, #0A6C4A, #0E8A5F) !important;
  transform: translateY(-1px);
}
button[kind="secondary"] {
  background: #FFFFFF !important;
  border: 1px solid var(--border-soft) !important;
  color: var(--ink-dark) !important;
}
button[kind="secondary"]:hover {
  border-color: var(--emerald) !important;
  color: var(--emerald-dark) !important;
  background: #F7FBF9 !important;
}

/* Pills & Badges */
.pill-row {
  display: flex;
  flex-wrap: wrap;
  gap: 0.45rem;
  margin-bottom: 0.8rem;
}
.ctx-pill {
  display: inline-flex;
  align-items: center;
  gap: 0.3rem;
  padding: 0.24rem 0.72rem;
  border-radius: 999px;
  font-size: 0.74rem;
  font-weight: 600;
  border: 1px solid transparent;
}
.pill-emerald { background: var(--emerald-soft); color: var(--emerald-dark); border-color: #C7EADB; }
.pill-gold    { background: var(--gold-soft);    color: #9A6F05;            border-color: #F4DFA2; }
.pill-neutral { background: #F1EFEA;             color: #4B5563;            border-color: #E2DDD2; }
.pill-crimson { background: var(--crimson-soft); color: #B91C1C;            border-color: #F8CACA; }

/* Indikator Tanda Vital di Bawah Slider */
.vital-hint {
  display: inline-block;
  font-size: 0.73rem;
  font-weight: 600;
  padding: 0.16rem 0.58rem;
  border-radius: 999px;
  margin-top: -0.32rem;
  margin-bottom: 0.45rem;
}
.vh-ok   { background: #E6F5EF; color: #065F46; border: 1px solid #C6E9DC; }
.vh-warn { background: #FEF6E0; color: #92400E; border: 1px solid #F4DFA2; }
.vh-bad  { background: #FDECEC; color: #991B1B; border: 1px solid #F8CACA; }

/* Tipografi Judul */
.section-title {
  font-family: 'Playfair Display', Georgia, serif;
  font-size: 1.78rem;
  font-weight: 700;
  color: var(--ink-dark);
  margin: 0.1rem 0 0.35rem 0;
  letter-spacing: -0.015em;
}
.section-sub {
  color: var(--ink-muted);
  font-size: 0.93rem;
  line-height: 1.56;
  margin-bottom: 0.95rem;
}

/* Kartu HTML Murni */
.card {
  background: var(--surface);
  border: 1px solid var(--border-soft);
  border-radius: 18px;
  padding: 1.15rem 1.25rem;
  box-shadow: 0 6px 20px rgba(24, 34, 30, 0.04);
  margin-bottom: 0.85rem;
}
.card-label {
  font-size: 0.72rem;
  font-weight: 700;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  color: var(--ink-muted);
  margin-bottom: 0.45rem;
}

/* ── KOMPONEN FAKTOR RISIKO DUA ARAH (BEBAS TABRAKAN TEKS) ── */
.imp-card {
  background: #FFFFFF;
  border: 1px solid var(--border-soft);
  border-radius: 18px;
  padding: 1.15rem 1.25rem;
  box-shadow: 0 6px 20px rgba(24, 34, 30, 0.04);
  margin-bottom: 0.85rem;
}
.imp-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  flex-wrap: wrap;
  gap: 0.5rem;
  margin-bottom: 0.75rem;
  padding-bottom: 0.55rem;
  border-bottom: 1px solid #F1EFEA;
}
.imp-legend {
  display: flex;
  align-items: center;
  gap: 0.85rem;
  font-size: 0.74rem;
  font-weight: 600;
  color: var(--ink-muted);
}
.leg-item {
  display: inline-flex;
  align-items: center;
  gap: 0.32rem;
}
.leg-dot {
  width: 9px;
  height: 9px;
  border-radius: 50%;
  display: inline-block;
}
.leg-red   { background: #DC2626; }
.leg-green { background: #0E8A5F; }

.imp-row {
  display: grid;
  grid-template-columns: minmax(140px, 1.2fr) 1.45fr 68px;
  align-items: center;
  gap: 0.75rem;
  padding: 0.5rem 0;
  border-bottom: 1px dashed #F1EFEA;
}
.imp-row:last-child {
  border-bottom: none;
  padding-bottom: 0.1rem;
}
@media (max-width: 640px) {
  .imp-row {
    grid-template-columns: 1.1fr 1.1fr 62px;
    gap: 0.45rem;
  }
}
.imp-info {
  min-width: 0;
}
.imp-name {
  font-size: 0.84rem;
  font-weight: 600;
  color: var(--ink-dark);
  line-height: 1.25;
}
.imp-sub {
  font-size: 0.73rem;
  color: var(--ink-muted);
  margin-top: 0.1rem;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.imp-track-wrap {
  display: flex;
  align-items: center;
  height: 22px;
  background: #F6F4EE;
  border-radius: 8px;
  padding: 0 5px;
  overflow: hidden;
}
.imp-half {
  flex: 1;
  height: 100%;
  display: flex;
  align-items: center;
}
.imp-left  { justify-content: flex-end; }
.imp-right { justify-content: flex-start; }
.imp-zero-line {
  width: 2px;
  height: 16px;
  background: #CBD5E1;
  flex-shrink: 0;
}
.imp-bar-neg {
  height: 10px;
  background: linear-gradient(90deg, #10B981, #0E8A5F);
  border-radius: 999px 0 0 999px;
}
.imp-bar-pos {
  height: 10px;
  background: linear-gradient(90deg, #EF4444, #DC2626);
  border-radius: 0 999px 999px 0;
}
.imp-val {
  text-align: center;
  font-variant-numeric: tabular-nums;
  font-size: 0.78rem;
  font-weight: 700;
  padding: 0.2rem 0.42rem;
  border-radius: 999px;
}
.imp-val-pos { background: #FDECEC; color: #B91C1C; }
.imp-val-neg { background: #E6F5EF; color: #065F46; }

/* Banner Hasil Utama */
.result-banner {
  border-radius: 16px;
  padding: 1.05rem 1.2rem;
  margin-bottom: 0.5rem;
  border: 1px solid transparent;
}
.res-safe { background: linear-gradient(135deg, #E8F7F1, #F5FCF9); border-color: #A7DFC8; }
.res-warn { background: linear-gradient(135deg, #FEF6E0, #FFFDF5); border-color: #F3D47E; }
.res-high { background: linear-gradient(135deg, #FDECEC, #FFF7F7); border-color: #F5B5B5; }
.res-title {
  font-family: 'Playfair Display', Georgia, serif;
  font-size: 1.35rem;
  font-weight: 700;
  margin: 0.25rem 0 0.2rem 0;
}

/* Poin Penjelasan Pasien & Diskusi Dokter */
.factor-item {
  display: flex;
  align-items: flex-start;
  gap: 0.55rem;
  padding: 0.52rem 0.75rem;
  border-radius: 10px;
  margin-bottom: 0.45rem;
  font-size: 0.83rem;
  line-height: 1.46;
}
.factor-risk { background: #FFF3F3; border-left: 3px solid #DC2626; color: #7F1D1D; }
.factor-warn { background: #FFFBEB; border-left: 3px solid #D97706; color: #78350F; }
.factor-good { background: #ECFDF5; border-left: 3px solid #0E8A5F; color: #065F46; }
.doc-item {
  display: flex;
  align-items: flex-start;
  gap: 0.55rem;
  padding: 0.5rem 0.72rem;
  border-radius: 10px;
  background: #FAF8F3;
  border: 1px solid var(--border-soft);
  margin-bottom: 0.42rem;
  font-size: 0.83rem;
  line-height: 1.45;
  color: var(--ink-dark);
}

/* KPI, CM, Champion, & Indikator */
.kpi-grid {
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 0.8rem;
  margin: 0.8rem 0 1.05rem 0;
}
@media (max-width: 820px) {
  .kpi-grid { grid-template-columns: repeat(2, 1fr); }
}
.kpi-card {
  background: var(--surface);
  border: 1px solid var(--border-soft);
  border-radius: 16px;
  padding: 0.9rem 0.95rem;
  box-shadow: 0 4px 14px rgba(24, 34, 30, 0.035);
}
.kpi-icon { font-size: 1.05rem; margin-bottom: 0.28rem; }
.kpi-val { font-size: 1.42rem; font-weight: 800; color: var(--ink-dark); font-variant-numeric: tabular-nums; line-height: 1.15; }
.kpi-desc { font-size: 0.75rem; color: var(--ink-muted); margin-top: 0.2rem; }

.fe-card {
  background: #FAF8F3;
  border: 1px solid var(--border-soft);
  border-radius: 14px;
  padding: 0.75rem 0.85rem;
  margin-bottom: 0.6rem;
}
.fe-top { display: flex; justify-content: space-between; align-items: center; gap: 0.35rem; }
.fe-name { font-size: 0.74rem; font-weight: 700; color: var(--ink-dark); }
.fe-val  { font-size: 1.18rem; font-weight: 800; color: var(--ink-dark); font-variant-numeric: tabular-nums; margin: 0.15rem 0; }
.fe-note { font-size: 0.74rem; color: var(--ink-muted); line-height: 1.35; }

.ekg-monitor {
  background: #0E1B16;
  border: 1px solid #1F3A30;
  border-radius: 14px;
  padding: 0.7rem 0.85rem;
  margin-top: 0.35rem;
  color: #D1FAE5;
}
.ekg-hdr {
  display: flex;
  justify-content: space-between;
  align-items: center;
  font-size: 0.72rem;
  font-family: monospace;
  color: #86EFAC;
  margin-bottom: 0.25rem;
}
@keyframes ekg-draw {
  0% { stroke-dashoffset: 900; }
  100% { stroke-dashoffset: 0; }
}
.ekg-trace {
  stroke-dasharray: 900;
  stroke-dashoffset: 0;
  animation: ekg-draw 2.2s ease-out 1;
}

.champion-card {
  background: linear-gradient(135deg, #0B6E4B 0%, #0E8A5F 58%, #129E6E 100%);
  color: #FFFFFF;
  border-radius: 20px;
  padding: 1.35rem 1.45rem;
  box-shadow: 0 12px 30px rgba(14, 138, 95, 0.24);
  height: 100%;
}
.champion-badge {
  display: inline-block;
  background: #F4C542;
  color: #422F00;
  font-size: 0.72rem;
  font-weight: 800;
  letter-spacing: 0.05em;
  padding: 0.22rem 0.65rem;
  border-radius: 999px;
}
.champion-big {
  font-size: 2.2rem;
  font-weight: 800;
  font-variant-numeric: tabular-nums;
  margin: 0.4rem 0 0.1rem 0;
}
.runner-card {
  background: #FFFFFF;
  border: 1px solid var(--border-soft);
  border-radius: 18px;
  padding: 1.15rem 1.25rem;
  box-shadow: 0 4px 14px rgba(24, 34, 30, 0.035);
  height: 100%;
}
.cm-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 0.55rem; margin-top: 0.5rem; }
.cm-cell { border-radius: 12px; padding: 0.7rem 0.5rem; text-align: center; font-variant-numeric: tabular-nums; }
.cm-num { font-size: 1.22rem; font-weight: 800; line-height: 1.1; }
.cm-lbl { font-size: 0.7rem; margin-top: 0.18rem; opacity: 0.92; }
.cm-tp  { background: #0E8A5F; color: #FFFFFF; }
.cm-tn  { background: #14B881; color: #FFFFFF; }
.cm-fp  { background: #FEF3C7; color: #92400E; border: 1px solid #FDE68A; }
.cm-fn  { background: #FEE2E2; color: #991B1B; border: 1px solid #FECACA; }

.app-footer {
  margin-top: 2.5rem;
  padding-top: 1.35rem;
  border-top: 1px solid var(--border-soft);
  text-align: center;
  color: var(--ink-muted);
  font-size: 0.8rem;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ── Label Klinis yang Jelas bagi Pasien ───────────────────────────────────────
CP_PATIENT_LABELS = {
    2: "Nyeri dada ringan / tidak menentu",
    3: "Nyeri bukan dari jantung (otot / lambung)",
    1: "Dada terasa ditekan / berat saat beraktivitas",
    4: "Tidak ada nyeri dada khas (hanya mudah lelah / sesak)",
}
CP_DOCTOR_LABELS = {
    1: "Typical Angina (Nyeri dada khas saat beban)",
    2: "Atypical Angina (Nyeri dada tidak khas)",
    3: "Non-Anginal Pain (Nyeri non-kardiak)",
    4: "Asymptomatic (Tanpa nyeri dada khas)",
}
ECG_LABELS = {
    0: "Normal",
    1: "Kelainan Gelombang ST-T",
    2: "Penebalan Otot Jantung Kiri (LVH)",
}
SLOPE_LABELS = {
    1: "Menanjak / Normal (Upsloping)",
    2: "Mendatar (Flat)",
    3: "Menurun (Downsloping)",
}

FEATURE_LABELS_PATIENT = {
    "age": "Usia",
    "sex": "Jenis Kelamin",
    "chest pain type": "Keluhan Dada",
    "resting bp s": "Tekanan Darah",
    "cholesterol": "Kolesterol Total",
    "fasting blood sugar": "Gula Darah Puasa",
    "resting ecg": "Rekam Jantung (EKG)",
    "max heart rate": "Detak Jantung Maks",
    "exercise angina": "Nyeri Saat Aktivitas",
    "oldpeak": "Penurunan Segmen ST",
    "ST slope": "Arah Segmen ST",
}


# ── Cached Data Loaders ───────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_clean_dataset() -> pd.DataFrame:
    path = os.path.join(DATA_DIR, "Heart_Disease_clean.csv")
    if os.path.exists(path):
        df = pd.read_csv(path)
    else:
        raw_path = os.path.join(DATA_DIR, "Heart_Disease.csv")
        df = pd.read_csv(raw_path, sep=";", encoding="latin1")
        if not pd.api.types.is_numeric_dtype(df["oldpeak"]):
            df["oldpeak"] = df["oldpeak"].astype(str).str.replace(",", ".", regex=False).astype(float)
        df = df.drop_duplicates().reset_index(drop=True)
        for col in ZERO_IMPUTE_COLS:
            df.loc[df[col] <= 0, col] = np.nan
            df[col] = df[col].fillna(df[col].median())
    return df


@st.cache_data(show_spinner=False)
def load_fe_dataset() -> pd.DataFrame:
    df = load_clean_dataset()
    return ClinicalHeartFeatureEngineer().fit_transform(df)


@st.cache_data(show_spinner=False)
def load_cohort_medians() -> Dict[str, Dict[str, float]]:
    fe_df = load_fe_dataset()
    healthy = fe_df[fe_df["target"] == 0].median(numeric_only=True).to_dict()
    sick = fe_df[fe_df["target"] == 1].median(numeric_only=True).to_dict()
    return {"healthy": healthy, "sick": sick}


@st.cache_data(show_spinner=False)
def load_experiment_tables() -> Tuple[pd.DataFrame, pd.DataFrame, dict]:
    exp_path = os.path.join(REPORTS_DIR, "all_experiment_results.csv")
    ovf_path = os.path.join(REPORTS_DIR, "overfitting_validation.csv")
    aud_path = os.path.join(REPORTS_DIR, "audit_dataset.json")

    df_exp = pd.read_csv(exp_path) if os.path.exists(exp_path) else pd.DataFrame()
    df_ovf = pd.read_csv(ovf_path) if os.path.exists(ovf_path) else pd.DataFrame()
    audit = json.load(open(aud_path, encoding="utf-8")) if os.path.exists(aud_path) else {}
    return df_exp, df_ovf, audit


@st.cache_data(show_spinner=False)
def load_fe_correlations() -> pd.DataFrame:
    fe_df = load_fe_dataset()
    corrs = fe_df[ENGINEERED_COLS].corrwith(fe_df["target"])
    desc_map = {
        "angina_cp_interaction": "Gabungan keluhan nyeri saat aktivitas & tipe keluhan dada",
        "st_ischemia_score": "Tingkat penurunan & kemiringan segmen ST pada EKG",
        "framingham_proxy_score": "Jumlah faktor risiko utama (usia, tensi, kolesterol, gula, jenis kelamin)",
        "hr_reserve_ratio": "Pencapaian detak jantung olahraga dibanding batas usia",
        "rpp_index": "Estimasi beban kerja & kebutuhan oksigen otot jantung",
        "chol_age_ratio": "Perbandingan kadar kolesterol terhadap usia",
    }
    rows = []
    for col in ENGINEERED_COLS:
        r = float(corrs[col])
        rows.append({
            "Fitur Rekayasa": col,
            "Korelasi Pearson (r)": round(r, 4),
            "Abs |r|": round(abs(r), 4),
            "Arah": "Menaikkan Risiko" if r >= 0 else "Menjaga Jantung Sehat",
            "Makna": desc_map[col],
        })
    return pd.DataFrame(rows).sort_values("Abs |r|", ascending=False).reset_index(drop=True)


try:
    META = get_model_metadata()
except Exception:
    META = {}

DF_CLEAN = load_clean_dataset()
DF_FE_ALL = load_fe_dataset()
COHORT_MEDIANS = load_cohort_medians()
DF_EXP, DF_OVF, AUDIT = load_experiment_tables()
DF_FE_CORR = load_fe_correlations()

BEST_MODEL_NAME = META.get("best_model", "S1_SVM")
BEST_SCENARIO   = META.get("best_model_scenario", "Skenario I")
BEST_METRICS    = META.get("best_metrics", {})
DEFAULT_THR     = float(META.get("decision_threshold", 0.35))
N_TOTAL_MODELS  = len(DF_EXP) if not DF_EXP.empty else 23

if not DF_EXP.empty and BEST_MODEL_NAME in DF_EXP["Model"].values:
    _best_row = DF_EXP[DF_EXP["Model"] == BEST_MODEL_NAME].iloc[0]
    BEST_TP, BEST_TN, BEST_FP, BEST_FN = (
        int(_best_row["TP"]), int(_best_row["TN"]), int(_best_row["FP"]), int(_best_row["FN"])
    )
else:
    BEST_TP, BEST_TN, BEST_FP, BEST_FN = 99, 61, 21, 3


# ── Contoh Kondisi Pasien (Untuk Mencoba Cepat) ───────────────────────────────
PRESETS: Dict[str, Dict[str, Any]] = {
    "sehat": {
        "title": "Kondisi Sehat & Aktif",
        "data": {
            "age": 36, "sex": 0, "chest pain type": 2, "resting bp s": 116,
            "cholesterol": 186, "fasting blood sugar": 0, "resting ecg": 0,
            "max heart rate": 174, "exercise angina": 0, "oldpeak": 0.0, "ST slope": 1,
        },
        "desc": "Tekanan darah & kolesterol normal, tidak ada keluhan nyeri saat olahraga.",
    },
    "waspada": {
        "title": "Tensi & Kolesterol Cukup Tinggi",
        "data": {
            "age": 49, "sex": 0, "chest pain type": 3, "resting bp s": 160,
            "cholesterol": 242, "fasting blood sugar": 0, "resting ecg": 0,
            "max heart rate": 152, "exercise angina": 0, "oldpeak": 1.0, "ST slope": 2,
        },
        "desc": "Tidak nyeri saat olahraga, namun tekanan darah 160 mmHg & segmen ST mendatar.",
    },
    "silent": {
        "title": "Mudah Sesak Tanpa Nyeri Khas",
        "data": {
            "age": 51, "sex": 1, "chest pain type": 4, "resting bp s": 138,
            "cholesterol": 228, "fasting blood sugar": 0, "resting ecg": 0,
            "max heart rate": 112, "exercise angina": 1, "oldpeak": 1.5, "ST slope": 2,
        },
        "desc": "Dada tidak nyeri tajam saat istirahat, tetapi terasa berat/sesak saat beraktivitas.",
    },
    "tinggi": {
        "title": "Keluhan Berat & Hasil EKG Menurun",
        "data": {
            "age": 58, "sex": 1, "chest pain type": 4, "resting bp s": 152,
            "cholesterol": 278, "fasting blood sugar": 1, "resting ecg": 1,
            "max heart rate": 118, "exercise angina": 1, "oldpeak": 2.4, "ST slope": 2,
        },
        "desc": "Tensi, kolesterol, & gula darah tinggi disertai penurunan segmen ST pada EKG.",
    },
}

HEALTHY_REFERENCE = {
    "age": 45,
    "sex": 0,
    "chest pain type": 2,
    "resting bp s": 118,
    "cholesterol": 188,
    "fasting blood sugar": 0,
    "resting ecg": 0,
    "max heart rate": 165,
    "exercise angina": 0,
    "oldpeak": 0.0,
    "ST slope": 1,
}


def _to_float(val: Any, default: float) -> float:
    if isinstance(val, (int, float, np.number)):
        return float(val)
    try:
        return float(str(val).strip())
    except Exception:
        s = str(val).lower()
        if any(w in s for w in ("tinggi", "ya", "positif", "> 120", "laki")):
            return 1.0
        if any(w in s for w in ("normal", "tidak", "perempuan", "≤ 120")):
            return 0.0
        return default


def normalize_patient_dict(d: Dict[str, Any]) -> Dict[str, Any]:
    """Pastikan seluruh nilai valid dan sesuai batas slider."""
    st_slope_val = int(round(_to_float(d.get("ST slope", 1), 1.0)))
    if st_slope_val not in (1, 2, 3):
        st_slope_val = 1
    cp_val = int(round(_to_float(d.get("chest pain type", 2), 2.0)))
    if cp_val not in (1, 2, 3, 4):
        cp_val = 2
    ecg_val = int(round(_to_float(d.get("resting ecg", 0), 0.0)))
    if ecg_val not in (0, 1, 2):
        ecg_val = 0

    return {
        "age": int(np.clip(round(_to_float(d.get("age", 50), 50.0)), 20, 90)),
        "sex": 1 if int(round(_to_float(d.get("sex", 1), 1.0))) == 1 else 0,
        "chest pain type": cp_val,
        "resting bp s": int(np.clip(round(_to_float(d.get("resting bp s", 130), 130.0)), 0, 220)),
        "cholesterol": int(np.clip(round(_to_float(d.get("cholesterol", 220), 220.0)), 0, 620)),
        "fasting blood sugar": 1 if int(round(_to_float(d.get("fasting blood sugar", 0), 0.0))) == 1 else 0,
        "resting ecg": ecg_val,
        "max heart rate": int(np.clip(round(_to_float(d.get("max heart rate", 145), 145.0)), 60, 210)),
        "exercise angina": 1 if int(round(_to_float(d.get("exercise angina", 0), 0.0))) == 1 else 0,
        "oldpeak": round(float(np.clip(_to_float(d.get("oldpeak", 0.0), 0.0), -3.0, 6.5)), 1),
        "ST slope": st_slope_val,
    }


# ── Inisialisasi Session State (Langsung ke "Cek Risiko Saya") ────────────────
if "active_tab" not in st.session_state:
    st.session_state["active_tab"] = "Cek Risiko"

if "patient_data" not in st.session_state:
    st.session_state["patient_data"] = normalize_patient_dict(PRESETS["waspada"]["data"])
if "patient_meta" not in st.session_state:
    st.session_state["patient_meta"] = {
        "title": "Data Pemeriksaan Saya",
        "notice": "",
    }
if "inp_threshold" not in st.session_state:
    st.session_state["inp_threshold"] = DEFAULT_THR
if "input_mode" not in st.session_state:
    st.session_state["input_mode"] = "📋 Pemeriksaan Dasar (Tanpa EKG)"
if "batch_demo_df" not in st.session_state:
    st.session_state["batch_demo_df"] = None


def _ekg_choice_from_norm(norm: Dict[str, Any]) -> int:
    if norm["ST slope"] == 1 and norm["oldpeak"] < 0.8:
        return 0
    if norm["ST slope"] in (2, 3) and norm["oldpeak"] >= 1.8:
        return 2
    return 1


def _populate_all_mode_keys(norm: Dict[str, Any]) -> None:
    """Isi key terpisah untuk mode Dasar (wb_*) dan mode Lengkap (wf_*) agar tidak pernah bentrok."""
    for _k, _v in norm.items():
        st.session_state[f"wb_{_k}"] = _v
        st.session_state[f"wf_{_k}"] = _v
    st.session_state["wb_ekg_choice"] = _ekg_choice_from_norm(norm)


# Sinkronisasi antrian perubahan widget sebelum widget diinstansiasi
if st.session_state.get("_pending_widget_sync"):
    _populate_all_mode_keys(st.session_state["_pending_widget_sync"])
    st.session_state["_pending_widget_sync"] = None


def on_input_mode_change() -> None:
    """Saat berpindah antara Pemeriksaan Dasar <-> Surat Lab Dokter, salin data terbaru ke kedua grup key."""
    _populate_all_mode_keys(st.session_state["patient_data"])


def set_patient_state(raw_dict: Dict[str, Any], title: str, notice: str = "") -> None:
    norm = normalize_patient_dict(raw_dict)
    st.session_state["patient_data"] = norm
    st.session_state["patient_meta"] = {"title": title, "notice": notice}
    st.session_state["_pending_widget_sync"] = norm


def sync_widget_key(prefix: str, field: str) -> Any:
    wkey = f"{prefix}_{field}"
    if wkey not in st.session_state:
        st.session_state[wkey] = st.session_state["patient_data"][field]
    return st.session_state[wkey]


# ── Helper Indikator, Grafik Faktor Rapi, EKG, & Panduan Dokter ──────────────
def vital_badge_html(kind: str, text: str) -> str:
    cls = {"ok": "vh-ok", "warn": "vh-warn", "bad": "vh-bad"}.get(kind, "vh-ok")
    return f'<div class="vital-hint {cls}">{text}</div>'


def classify_bp_hint(bp: int) -> str:
    if bp == 0:
        return vital_badge_html("warn", "Belum diisi (0) → menggunakan estimasi rata-rata 130 mmHg")
    if bp < 120:
        return vital_badge_html("ok", f"🟢 Normal ({bp} mmHg)")
    if bp < 130:
        return vital_badge_html("ok", f"🟢 Normal cenderung tinggi ({bp} mmHg)")
    if bp < 140:
        return vital_badge_html("warn", f"🟡 Pra-hipertensi ({bp} mmHg)")
    return vital_badge_html("bad", f"🔴 Tekanan darah tinggi ({bp} mmHg)")


def classify_chol_hint(chol: int) -> str:
    if chol == 0:
        return vital_badge_html("warn", "Belum diisi (0) → menggunakan estimasi rata-rata 238 mg/dL")
    if chol < 200:
        return vital_badge_html("ok", f"🟢 Normal ({chol} mg/dL)")
    if chol < 240:
        return vital_badge_html("warn", f"🟡 Cukup tinggi ({chol} mg/dL)")
    return vital_badge_html("bad", f"🔴 Kolesterol tinggi ({chol} mg/dL)")


def classify_hr_hint(hr: int, age: int) -> str:
    target_max = max(220 - age, 100)
    ratio = hr / target_max
    if ratio >= 0.85:
        return vital_badge_html("ok", f"🟢 Respons detak jantung baik ({ratio*100:.0f}% dari target usia)")
    if ratio >= 0.75:
        return vital_badge_html("warn", f"🟡 Respons detak jantung cukup ({ratio*100:.0f}% dari target usia)")
    return vital_badge_html("bad", f"🔴 Detak jantung olahraga rendah ({ratio*100:.0f}% dari target usia)")


def format_patient_value(col: str, raw: Dict[str, Any]) -> str:
    """Tampilkan nilai milik pasien secara ringkas di bawah nama faktor."""
    v = raw[col]
    if col == "age":
        return f"{int(v)} tahun"
    if col == "sex":
        return "Laki-laki" if int(v) == 1 else "Perempuan"
    if col == "chest pain type":
        return {
            1: "Nyeri menekan saat beban",
            2: "Nyeri ringan tidak khas",
            3: "Nyeri non-jantung",
            4: "Tanpa nyeri dada khas",
        }[int(v)]
    if col == "resting bp s":
        return "Estimasi 130 mmHg" if v <= 0 else f"{int(v)} mmHg"
    if col == "cholesterol":
        return "Estimasi 238 mg/dL" if v <= 0 else f"{int(v)} mg/dL"
    if col == "fasting blood sugar":
        return "> 120 mg/dL" if int(v) == 1 else "≤ 120 mg/dL"
    if col == "resting ecg":
        return ECG_LABELS[int(v)]
    if col == "max heart rate":
        return f"{int(v)} bpm"
    if col == "exercise angina":
        return "Muncul nyeri/sesak" if int(v) == 1 else "Tidak ada nyeri"
    if col == "oldpeak":
        return f"{float(v):.1f} mm"
    if col == "ST slope":
        return {1: "Menanjak (Normal)", 2: "Mendatar (Flat)", 3: "Menurun"}[int(v)]
    return str(v)


def compute_local_feature_impacts(raw_input: Dict[str, Any], base_prob: float) -> pd.DataFrame:
    """Hitung seberapa besar tiap kondisi pasien menaikkan/menurunkan risiko dibanding kondisi sehat."""
    rows = []
    for col, label_id in FEATURE_LABELS_PATIENT.items():
        alt_input = dict(raw_input)
        alt_input[col] = HEALTHY_REFERENCE[col]
        alt_prob = predict(alt_input)["prob_sakit"]
        delta_pct = (base_prob - alt_prob) * 100.0
        rows.append({
            "Fitur": label_id,
            "Kolom": col,
            "Nilai_Pasien": format_patient_value(col, raw_input),
            "Delta_Pct": round(delta_pct, 1),
            "Abs_Delta": round(abs(delta_pct), 2),
        })
    df_imp = pd.DataFrame(rows).sort_values("Abs_Delta", ascending=False).reset_index(drop=True)
    return df_imp


def build_impact_card_html(df_imp: pd.DataFrame) -> str:
    """
    Bangun komponen HTML/CSS batang dua arah yang rapi, sejajar, dan 100% bebas teks bertumpuk.
    Menyaring faktor bernilai ~0.0% agar tampilan fokus pada faktor yang benar-benar berpengaruh.
    """
    active = df_imp[df_imp["Abs_Delta"] >= 0.2].head(7)
    if active.empty:
        active = df_imp.head(5)

    max_abs = max(float(active["Abs_Delta"].max()), 5.0)
    rows_html = ""
    for _, r in active.iterrows():
        delta = float(r["Delta_Pct"])
        w_pct = min(98.0, max(5.0, (abs(delta) / max_abs) * 96.0))
        if delta >= 0:
            left_bar = ""
            right_bar = f'<div class="imp-bar-pos" style="width:{w_pct:.1f}%;"></div>'
            val_cls = "imp-val-pos"
            val_txt = f"+{delta:.1f}%"
        else:
            left_bar = f'<div class="imp-bar-neg" style="width:{w_pct:.1f}%;"></div>'
            right_bar = ""
            val_cls = "imp-val-neg"
            val_txt = f"{delta:.1f}%"

        rows_html += (
            f'<div class="imp-row">'
            f'<div class="imp-info">'
            f'<div class="imp-name">{html.escape(str(r["Fitur"]))}</div>'
            f'<div class="imp-sub">{html.escape(str(r["Nilai_Pasien"]))}</div>'
            f'</div>'
            f'<div class="imp-track-wrap">'
            f'<div class="imp-half imp-left">{left_bar}</div>'
            f'<div class="imp-zero-line"></div>'
            f'<div class="imp-half imp-right">{right_bar}</div>'
            f'</div>'
            f'<div class="imp-val {val_cls}">{val_txt}</div>'
            f'</div>'
        )

    return (
        f'<div class="imp-card">'
        f'<div class="imp-header">'
        f'<span class="card-label" style="margin:0;">FAKTOR YANG MEMPENGARUHI RISIKO ANDA</span>'
        f'<div class="imp-legend">'
        f'<span class="leg-item"><span class="leg-dot leg-red"></span>Menaikkan risiko</span>'
        f'<span class="leg-item"><span class="leg-dot leg-green"></span>Menjaga tetap sehat</span>'
        f'</div>'
        f'</div>'
        f'{rows_html}'
        f'</div>'
    )


def build_svg_ekg_html(oldpeak: float, st_slope: int, max_hr: int) -> str:
    """Ilustrasi visual segmen ST pada rekaman EKG pasien."""
    base_y = 70.0
    st_shift = float(np.clip(oldpeak, -2.5, 5.0)) * 8.2
    j_y = base_y + st_shift

    if st_slope == 1:
        st_end_y, t_peak_y = j_y - 10.0, base_y - 21.0
        slope_tag = "Menanjak (Normal)"
        trace_col = "#34D399" if oldpeak < 1.0 else "#FBBF24"
    elif st_slope == 2:
        st_end_y, t_peak_y = j_y, base_y - 12.0 + (st_shift * 0.35)
        slope_tag = "Mendatar (Perlu Perhatian)"
        trace_col = "#FBBF24" if oldpeak < 1.5 else "#F87171"
    else:
        st_end_y = j_y + 11.0
        t_peak_y = st_end_y + 6.0
        slope_tag = "Menurun (Tanda Beban Koroner)"
        trace_col = "#F87171"

    def _beat_path(x0: float) -> str:
        return (
            f"L {x0+18:.1f} {base_y:.1f} "
            f"Q {x0+28:.1f} {base_y-13:.1f} {x0+38:.1f} {base_y:.1f} "
            f"L {x0+52:.1f} {base_y:.1f} "
            f"L {x0+58:.1f} {base_y+9:.1f} "
            f"L {x0+66:.1f} {base_y-48:.1f} "
            f"L {x0+74:.1f} {max(base_y+19, j_y+6):.1f} "
            f"L {x0+80:.1f} {j_y:.1f} "
            f"L {x0+114:.1f} {st_end_y:.1f} "
            f"Q {x0+132:.1f} {t_peak_y:.1f} {x0+150:.1f} {base_y:.1f} "
            f"L {x0+185:.1f} {base_y:.1f} "
        )

    path_d = f"M 8 {base_y:.1f} " + _beat_path(18) + _beat_path(235) + f"L 492 {base_y:.1f}"
    grid_lines = "".join(
        f'<line x1="0" y1="{y}" x2="500" y2="{y}" stroke="#193329" stroke-width="0.8"/>'
        for y in range(16, 128, 18)
    ) + "".join(
        f'<line x1="{x}" y1="0" x2="{x}" y2="128" stroke="#193329" stroke-width="0.8"/>'
        for x in range(20, 500, 25)
    )

    return (
        f'<div class="ekg-monitor">'
        f'<div class="ekg-hdr">'
        f'<span>ILUSTRASI GELOMBANG EKG ANDA · {max_hr} BPM</span>'
        f'<span>Penurunan ST {oldpeak:+.1f} mm · {slope_tag}</span>'
        f'</div>'
        f'<svg viewBox="0 0 500 128" width="100%" height="114" xmlns="http://www.w3.org/2000/svg">'
        f'{grid_lines}'
        f'<line x1="0" y1="{base_y:.1f}" x2="500" y2="{base_y:.1f}" stroke="#476B5C" stroke-dasharray="4 4" stroke-width="1"/>'
        f'<circle cx="98" cy="{j_y:.1f}" r="3.8" fill="{trace_col}"/>'
        f'<circle cx="315" cy="{j_y:.1f}" r="3.8" fill="{trace_col}"/>'
        f'<path class="ekg-trace" d="{path_d}" fill="none" stroke="{trace_col}" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/>'
        f'<text x="104" y="{min(120.0, j_y + 15.0):.1f}" fill="#A7F3D0" font-size="10" font-family="monospace">Segmen ST ({oldpeak:+.1f} mm)</text>'
        f'</svg>'
        f'</div>'
    )


def build_risk_gauge(prob_sakit: float, threshold: float) -> go.Figure:
    """Speedometer bersih untuk menampilkan persentase indikasi risiko pasien."""
    pct = prob_sakit * 100.0
    thr_pct = threshold * 100.0
    high_cut = max(65.0, thr_pct + 25.0)
    bar_color = "#DC2626" if pct >= high_cut else ("#D97706" if pct >= thr_pct else "#0E8A5F")

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=pct,
            number={"suffix": "%", "font": {"size": 38, "color": bar_color, "family": "Plus Jakarta Sans"}},
            title={"text": "Estimasi Tingkat Risiko Jantung Anda", "font": {"size": 12, "color": "#5A6760"}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#9CA3AF"},
                "bar": {"color": bar_color, "thickness": 0.32},
                "bgcolor": "#FAF8F3",
                "borderwidth": 1,
                "bordercolor": "#E6E0D4",
                "steps": [
                    {"range": [0, thr_pct], "color": "#E6F5EF"},
                    {"range": [thr_pct, high_cut], "color": "#FEF6E0"},
                    {"range": [high_cut, 100], "color": "#FDECEC"},
                ],
                "threshold": {
                    "line": {"color": "#18221E", "width": 3.5},
                    "thickness": 0.80,
                    "value": thr_pct,
                },
            },
        )
    )
    fig.update_layout(
        height=205,
        margin=dict(l=18, r=18, t=34, b=6),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Plus Jakarta Sans"),
    )
    return fig


def build_patient_radar(raw_input: Dict[str, Any], fe: Dict[str, float]) -> go.Figure:
    """Peta perbandingan tanda vital Anda terhadap rata-rata jantung sehat & pasien jantung."""
    axes = [
        "Usia",
        "Tekanan Darah",
        "Kolesterol",
        "Rendahnya HR Olahraga",
        "Penurunan ST (EKG)",
        "Akumulasi Risiko",
    ]

    def _norm(age_v: float, bp_v: float, chol_v: float, hr_v: float, oldp_v: float, fram_v: float) -> List[float]:
        bp_eff = 130.0 if bp_v <= 0 else bp_v
        chol_eff = 238.0 if chol_v <= 0 else chol_v
        return [
            float(np.clip((age_v - 25.0) / 55.0 * 100.0, 0, 100)),
            float(np.clip((bp_eff - 90.0) / 100.0 * 100.0, 0, 100)),
            float(np.clip((chol_eff - 120.0) / 260.0 * 100.0, 0, 100)),
            float(np.clip((200.0 - hr_v) / 130.0 * 100.0, 0, 100)),
            float(np.clip(max(0.0, oldp_v) / 4.0 * 100.0, 0, 100)),
            float(np.clip(fram_v / 5.0 * 100.0, 0, 100)),
        ]

    h_med = COHORT_MEDIANS["healthy"]
    s_med = COHORT_MEDIANS["sick"]

    p_vals = _norm(
        raw_input["age"], raw_input["resting bp s"], raw_input["cholesterol"],
        raw_input["max heart rate"], raw_input["oldpeak"], fe.get("framingham_proxy_score", 0.0),
    )
    h_vals = _norm(
        h_med["age"], h_med["resting bp s"], h_med["cholesterol"],
        h_med["max heart rate"], h_med["oldpeak"], h_med["framingham_proxy_score"],
    )
    s_vals = _norm(
        s_med["age"], s_med["resting bp s"], s_med["cholesterol"],
        s_med["max heart rate"], s_med["oldpeak"], s_med["framingham_proxy_score"],
    )

    axes_closed = axes + [axes[0]]
    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=h_vals + [h_vals[0]], theta=axes_closed, fill="toself",
        name="Rata-rata Jantung Sehat",
        line=dict(color="#0E8A5F", width=2, dash="dot"),
        fillcolor="rgba(14, 138, 95, 0.10)",
    ))
    fig.add_trace(go.Scatterpolar(
        r=s_vals + [s_vals[0]], theta=axes_closed, fill="toself",
        name="Rata-rata Pasien Jantung",
        line=dict(color="#DC2626", width=2, dash="dash"),
        fillcolor="rgba(220, 38, 38, 0.08)",
    ))
    fig.add_trace(go.Scatterpolar(
        r=p_vals + [p_vals[0]], theta=axes_closed, fill="toself",
        name="Kondisi Anda",
        line=dict(color="#C99712", width=3),
        fillcolor="rgba(201, 151, 18, 0.22)",
    ))
    fig.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 100], showticklabels=False, gridcolor="#E6E0D4"),
            angularaxis=dict(gridcolor="#E6E0D4"),
            bgcolor="#FAF8F3",
        ),
        legend=dict(orientation="h", yanchor="bottom", y=-0.22, xanchor="center", x=0.5),
        height=310,
        margin=dict(l=35, r=35, t=18, b=52),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Plus Jakarta Sans", size=11, color="#18221E"),
    )
    return fig


def build_patient_findings(raw: dict, fe: dict) -> List[Tuple[str, str]]:
    """Ringkasan arti hasil pemeriksaan langsung untuk pasien (tanpa label berlebih)."""
    items: List[Tuple[str, str]] = []

    cp = raw["chest pain type"]
    ang = raw["exercise angina"]
    if cp == 4 and ang == 1:
        items.append((
            "risk",
            "<b>Sesak / Berat Saat Aktivitas Meski Tanpa Nyeri Tajam:</b> Pola ini sering berkaitan dengan kurangnya aliran darah ke otot jantung saat bekerja lebih keras.",
        ))
    elif cp == 4:
        items.append((
            "warn",
            "<b>Tanpa Nyeri Dada Khas:</b> Gangguan jantung koroner tidak selalu disertai nyeri dada tajam; banyak kasus terdeteksi justru dari hasil tensi, lab, dan EKG.",
        ))
    elif ang == 1:
        items.append((
            "risk",
            "<b>Muncul Nyeri / Sesak Saat Aktivitas:</b> Menandakan jantung membutuhkan pasokan oksigen lebih banyak ketika Anda bergerak atau berolahraga.",
        ))
    else:
        items.append((
            "good",
            "<b>Tidak Ada Keluhan Nyeri Saat Beraktivitas:</b> Jantung Anda merespons beban aktivitas harian tanpa keluhan angina.",
        ))

    oldp = raw["oldpeak"]
    slope = raw["ST slope"]
    if slope in (2, 3) and oldp >= 1.5:
        items.append((
            "risk",
            f"<b>Perubahan Segmen ST pada EKG ({oldp:.1f} mm, {'Mendatar' if slope == 2 else 'Menurun'}):</b> Merupakan tanda penting adanya hambatan aliran darah koroner yang perlu dikonfirmasi dokter.",
        ))
    elif slope in (2, 3):
        items.append((
            "warn",
            f"<b>Gelombang Segmen ST {'Mendatar' if slope == 2 else 'Menurun'}:</b> Pola rekaman jantung ini patut dikonsultasikan lebih lanjut kepada dokter.",
        ))
    else:
        items.append((
            "good",
            "<b>Pola Segmen ST Normal (Menanjak):</b> Gambaran listrik jantung saat aktivitas tidak menunjukkan penurunan segmen ST yang mengkhawatirkan.",
        ))

    bp = raw["resting bp s"]
    chol = raw["cholesterol"]
    if bp == 0 or chol == 0:
        items.append((
            "warn",
            "<b>Sebagian Data Lab Belum Diisi:</b> Sistem memakai nilai rata-rata sementara. Lengkapi dengan angka tensi & kolesterol asli Anda untuk hasil lebih akurat.",
        ))
    else:
        if bp >= 140:
            items.append(("risk", f"<b>Tekanan Darah Tinggi ({bp:.0f} mmHg):</b> Membuat otot jantung bekerja lebih berat memompa darah."))
        elif bp >= 130:
            items.append(("warn", f"<b>Tekanan Darah Mulai Meningkat ({bp:.0f} mmHg):</b> Sebaiknya mulai kurangi konsumsi garam dan pantau berkala."))
        else:
            items.append(("good", f"<b>Tekanan Darah Terjaga ({bp:.0f} mmHg):</b> Berada dalam batas aman."))

        if chol >= 240:
            items.append(("risk", f"<b>Kolesterol Total Tinggi ({chol:.0f} mg/dL):</b> Berisiko memicu penumpukan plak pada pembuluh darah jantung."))
        elif chol >= 200:
            items.append(("warn", f"<b>Kolesterol Cukup Tinggi ({chol:.0f} mg/dL):</b> Disarankan cek rincian kolesterol jahat (LDL) dan kolesterol baik (HDL)."))
        else:
            items.append(("good", f"<b>Kolesterol Terkendali ({chol:.0f} mg/dL):</b> Di bawah batas 200 mg/dL."))

    hr_ratio = fe.get("hr_reserve_ratio", 0.0)
    if hr_ratio < 0.78:
        items.append((
            "warn",
            f"<b>Detak Jantung Puncak Cenderung Rendah ({raw['max heart rate']:.0f} bpm):</b> Di bawah rata-rata kapasitas detak jantung untuk usia Anda.",
        ))
    elif hr_ratio >= 0.85:
        items.append((
            "good",
            f"<b>Kebugaran Detak Jantung Baik ({raw['max heart rate']:.0f} bpm):</b> Kapasitas detak jantung Anda sesuai dengan target usia.",
        ))

    if raw["fasting blood sugar"] == 1:
        items.append(("warn", "<b>Gula Darah Puasa > 120 mg/dL:</b> Gula darah tinggi dapat mempercepat kekakuan pembuluh darah jantung."))

    return items


def build_doctor_discussion_points(raw: dict, res: dict) -> List[str]:
    """Daftar pertanyaan praktis untuk dibawa pasien saat berkonsultasi mengenai vonis/pemeriksaan dokter."""
    pts: List[str] = []
    if res["label"] == 1:
        pts.append("Tanyakan kepada dokter apakah Anda memerlukan pemeriksaan lanjutan seperti **EKG Treadmill (uji beban)** atau **Ekokardiografi (USG jantung)** untuk memastikan kondisi pembuluh koroner.")
    if raw["ST slope"] in (2, 3) or raw["oldpeak"] >= 1.0:
        pts.append(f"Minta penjelasan dokter mengenai catatan **segmen ST ({raw['oldpeak']:.1f} mm, {SLOPE_LABELS[int(raw['ST slope'])]})** pada hasil EKG Anda.")
    if raw["chest pain type"] == 4 and res["label"] == 1:
        pts.append("Sampaikan bahwa meski Anda **tidak merasakan nyeri dada tajam**, Anda ingin memastikan apakah ada tanda penyempitan pembuluh darah tanpa gejala (*silent ischemia*).")
    if raw["resting bp s"] >= 135 or raw["cholesterol"] >= 220 or raw["fasting blood sugar"] == 1:
        pts.append("Diskusikan target angka aman untuk **tekanan darah, kolesterol LDL, dan gula darah**, serta apakah cukup dengan perbaikan pola makan atau perlu obat rutin.")
    if not pts:
        pts.append("Tanyakan jadwal pemeriksaan kesehatan rutin berikutnya (setiap 6–12 bulan) serta jenis olahraga yang paling sesuai untuk menjaga kesehatan jantung Anda.")
    return pts


def generate_patient_report_html(
    raw: Dict[str, Any],
    res: Dict[str, Any],
    zone_heading: str,
    rekomendasi: str,
    findings: List[Tuple[str, str]],
    doc_points: List[str],
) -> str:
    """Ringkasan pemeriksaan rapi yang dapat diunduh/dicetak pasien untuk dibawa ke dokter."""
    ts = datetime.now().strftime("%d %b %Y, %H:%M WIB")
    prob_pct = res["prob_sakit"] * 100.0
    badge_bg = "#FDECEC" if prob_pct >= 65 else ("#FEF6E0" if res["label"] == 1 else "#E6F5EF")
    badge_fg = "#991B1B" if prob_pct >= 65 else ("#92400E" if res["label"] == 1 else "#065F46")
    findings_li = "".join(f"<li style='margin-bottom:6px;'>{txt}</li>" for _, txt in findings)
    doc_li = "".join(f"<li style='margin-bottom:6px;'>{txt.replace('**', '')}</li>" for txt in doc_points)

    return f"""<!DOCTYPE html>
<html lang="id">
<head>
<meta charset="utf-8">
<title>Ringkasan Evaluasi Jantung — CardioCDSS</title>
<style>
  body {{ font-family: 'Segoe UI', Arial, sans-serif; background:#FAF8F3; color:#18221E; max-width:780px; margin:24px auto; padding:24px; }}
  .box {{ background:#FFFFFF; border:1px solid #E6E0D4; border-radius:16px; padding:18px 22px; margin-bottom:14px; }}
  .verdict {{ background:{badge_bg}; color:{badge_fg}; border-radius:14px; padding:16px 20px; margin-bottom:14px; }}
  table {{ width:100%; border-collapse:collapse; font-size:14px; }}
  th, td {{ text-align:left; padding:8px 10px; border-bottom:1px solid #EFECE5; }}
  th {{ color:#5A6760; font-size:12px; text-transform:uppercase; }}
  .foot {{ font-size:12px; color:#5A6760; text-align:center; margin-top:18px; line-height:1.5; }}
</style>
</head>
<body>
  <div class="box">
    <div style="display:flex;justify-content:space-between;align-items:center;">
      <h2 style="margin:0;color:#0E8A5F;">♥ Ringkasan Evaluasi Kesehatan Jantung</h2>
      <span style="font-size:12px;color:#5A6760;">{ts}</span>
    </div>
    <p style="margin:6px 0 0 0;font-size:13px;color:#5A6760;">Dokumen pendamping untuk dibawa saat konsultasi dokter</p>
  </div>
  <div class="verdict">
    <div style="font-size:12px;font-weight:700;text-transform:uppercase;">Hasil Evaluasi Awal</div>
    <div style="font-size:23px;font-weight:800;margin:4px 0;">{zone_heading} ({prob_pct:.1f}%)</div>
    <div style="font-size:14px;">{rekomendasi}</div>
  </div>
  <div class="box">
    <h3 style="margin-top:0;font-size:16px;">Data Pemeriksaan Anda</h3>
    <table>
      <tr><th>Pemeriksaan</th><th>Nilai Anda</th><th>Pemeriksaan</th><th>Nilai Anda</th></tr>
      <tr><td>Usia / Jenis Kelamin</td><td>{raw['age']:.0f} thn / {'Laki-laki' if raw['sex']==1 else 'Perempuan'}</td><td>Detak Jantung Maks</td><td>{raw['max heart rate']:.0f} bpm</td></tr>
      <tr><td>Keluhan Dada</td><td>{html.escape(format_patient_value('chest pain type', raw))}</td><td>Nyeri Saat Aktivitas</td><td>{'Ya' if raw['exercise angina']==1 else 'Tidak'}</td></tr>
      <tr><td>Tekanan Darah</td><td>{html.escape(format_patient_value('resting bp s', raw))}</td><td>Hasil EKG Istirahat</td><td>{html.escape(ECG_LABELS[int(raw['resting ecg'])])}</td></tr>
      <tr><td>Kolesterol Total</td><td>{html.escape(format_patient_value('cholesterol', raw))}</td><td>Segmen ST (EKG)</td><td>{raw['oldpeak']:.1f} mm ({html.escape(SLOPE_LABELS[int(raw['ST slope'])])})</td></tr>
      <tr><td>Gula Darah Puasa</td><td>{'> 120 mg/dL' if raw['fasting blood sugar']==1 else '≤ 120 mg/dL'}</td><td>Status Skrining</td><td>{'Perlu Konfirmasi Dokter' if res['label']==1 else 'Risiko Rendah'}</td></tr>
    </table>
  </div>
  <div class="box">
    <h3 style="margin-top:0;font-size:16px;">Catatan Kondisi Anda</h3>
    <ul style="font-size:14px;line-height:1.55;padding-left:18px;margin-bottom:0;">{findings_li}</ul>
  </div>
  <div class="box">
    <h3 style="margin-top:0;font-size:16px;">Hal yang Dapat Ditanyakan kepada Dokter</h3>
    <ul style="font-size:14px;line-height:1.55;padding-left:18px;margin-bottom:0;">{doc_li}</ul>
  </div>
  <div class="foot">
    Catatan Penting: Hasil evaluasi ini berfungsi sebagai alat bantu informasi pendamping konsultasi dan <b>bukan pengganti diagnosis resmi dokter</b>.<br>
    CardioCDSS · Universitas Dian Nuswantoro Semarang
  </div>
</body>
</html>"""


# ── Header / Top Navigation Bar ───────────────────────────────────────────────
st.markdown(
    f"""
<div class="top-navbar">
  <div class="brand-wrap">
    <span class="brand-icon">♥</span>
    <span class="brand-name">Cardio<span class="brand-accent">CDSS</span></span>
  </div>
  <div style="font-size:0.83rem;color:#5A6760;font-weight:500;">
    Pendamping Evaluasi Risiko Jantung &amp; Konsultasi Dokter
  </div>
  <div class="engine-pill">
    <span class="status-dot"></span>
    Akurasi Deteksi Dini {BEST_METRICS.get('Recall', 0.9706)*100:.1f}% · Teruji 918 Rekam Medis
  </div>
</div>
""",
    unsafe_allow_html=True,
)

nav_cols = st.columns([0.5, 1.25, 1.15, 1.15, 1.15, 0.5])
tab_meta = [
    ("Cek Risiko", "🩺 Cek Risiko Saya"),
    ("Panduan", "💡 Panduan Konsultasi"),
    ("Dataset", "📊 Data Medis"),
    ("Model Arena", "🛡️ Akurasi Sistem AI"),
]
for idx, (tab_id, tab_label) in enumerate(tab_meta):
    is_active = st.session_state["active_tab"] == tab_id
    with nav_cols[idx + 1]:
        if st.button(
            tab_label,
            key=f"nav_{tab_id}",
            type="primary" if is_active else "secondary",
            width="stretch",
        ):
            st.session_state["active_tab"] = tab_id
            st.rerun()

st.markdown("<div style='height:0.35rem'></div>", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1: CEK RISIKO SAYA (HALAMAN UTAMA PASIEN)
# ══════════════════════════════════════════════════════════════════════════════
if st.session_state["active_tab"] == "Cek Risiko":
    st.markdown(
        """
<h2 class="section-title">Cek Risiko Penyakit Jantung Anda</h2>
<p class="section-sub">
  Masukkan keluhan atau angka hasil pemeriksaan Anda untuk melihat gambaran risiko jantung dan menyiapkan poin diskusi bersama dokter.
</p>
""",
        unsafe_allow_html=True,
    )

    # Baris Contoh Cepat (Opsional jika ingin mencoba simulasi lebih dulu)
    with st.container(border=True, key="card_presets"):
        st.markdown(
            "<div style='display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.4rem;margin-bottom:0.4rem;'>"
            "<span class='card-label' style='margin:0;'>INGIN MENCOBA SIMULASI LEBIH DULU? PILIH CONTOH KONDISI:</span>"
            "<span style='font-size:0.74rem;color:#5A6760;'>Atau langsung isi data milik Anda pada formulir di kiri bawah</span>"
            "</div>",
            unsafe_allow_html=True,
        )
        p1, p2, p3, p4 = st.columns(4, gap="small")
        with p1:
            if st.button("🟢 Kondisi Bugar", key="btn_preset_sehat", width="stretch", help=PRESETS["sehat"]["desc"]):
                pr = PRESETS["sehat"]
                set_patient_state(pr["data"], pr["title"], pr["desc"])
                st.rerun()
        with p2:
            if st.button("🟡 Tensi & Kolesterol Tinggi", key="btn_preset_borderline", width="stretch", help=PRESETS["waspada"]["desc"]):
                pr = PRESETS["waspada"]
                set_patient_state(pr["data"], pr["title"], pr["desc"])
                st.rerun()
        with p3:
            if st.button("🟠 Mudah Sesak Tanpa Nyeri", key="btn_preset_silent", width="stretch", help=PRESETS["silent"]["desc"]):
                pr = PRESETS["silent"]
                set_patient_state(pr["data"], pr["title"], pr["desc"])
                st.rerun()
        with p4:
            if st.button("🔴 Keluhan & EKG Menurun", key="btn_preset_tinggi", width="stretch", help=PRESETS["tinggi"]["desc"]):
                pr = PRESETS["tinggi"]
                set_patient_state(pr["data"], pr["title"], pr["desc"])
                st.rerun()

        if st.session_state["patient_meta"].get("notice"):
            st.caption(f"Contoh dimuat: **{st.session_state['patient_meta']['title']}** — {st.session_state['patient_meta']['notice']}")

    st.markdown("<div style='height:0.35rem'></div>", unsafe_allow_html=True)

    # ── 2 KOLOM UTAMA: FORMULIR PASIEN (KIRI) | HASIL & PENDAMPING DOKTER (KANAN)
    form_col, out_col = st.columns([1.0, 1.1], gap="large")

    with form_col:
        mode = st.segmented_control(
            "Jenis Data yang Anda Miliki",
            options=["📋 Pemeriksaan Dasar (Tanpa EKG)", "📄 Sesuai Surat Lab & EKG Dokter"],
            key="input_mode",
            on_change=on_input_mode_change,
            label_visibility="collapsed",
        ) or "📋 Pemeriksaan Dasar (Tanpa EKG)"

        p_cur = st.session_state["patient_data"]

        if mode == "📋 Pemeriksaan Dasar (Tanpa EKG)":
            with st.container(border=True, key="card_basic_1"):
                st.markdown("<div class='card-label'>1 · DATA DIRI &amp; KELUHAN DADA</div>", unsafe_allow_html=True)
                mc1, mc2 = st.columns(2)
                with mc1:
                    sync_widget_key("wb", "age")
                    age = st.slider("Usia Anda (tahun)", 20, 90, key="wb_age")
                with mc2:
                    sync_widget_key("wb", "sex")
                    sex = st.selectbox(
                        "Jenis Kelamin",
                        options=[1, 0],
                        key="wb_sex",
                        format_func=lambda x: "Laki-laki" if x == 1 else "Perempuan",
                    )

                sync_widget_key("wb", "chest pain type")
                chest_pain = st.selectbox(
                    "Keluhan yang Dirasakan di Area Dada",
                    options=[2, 3, 1, 4],
                    key="wb_chest pain type",
                    format_func=lambda x: CP_PATIENT_LABELS[x],
                )
                sync_widget_key("wb", "exercise angina")
                exercise_angina = st.radio(
                    "Apakah dada terasa nyeri atau sesak berat saat olahraga / naik tangga?",
                    options=[0, 1],
                    key="wb_exercise angina",
                    horizontal=True,
                    format_func=lambda x: "Tidak" if x == 0 else "Ya, muncul saat beraktivitas",
                )

            with st.container(border=True, key="card_basic_2"):
                st.markdown("<div class='card-label'>2 · TEKANAN DARAH, KOLESTEROL &amp; GULA DARAH</div>", unsafe_allow_html=True)
                vc1, vc2 = st.columns(2)
                with vc1:
                    sync_widget_key("wb", "resting bp s")
                    resting_bp = st.slider(
                        "Tekanan Darah Sistolik (mmHg)",
                        0, 220, key="wb_resting bp s",
                        help="Angka atas pada tensimeter (misal 120 pada 120/80). Isi 0 jika belum tahu.",
                    )
                    st.markdown(classify_bp_hint(resting_bp), unsafe_allow_html=True)
                with vc2:
                    sync_widget_key("wb", "cholesterol")
                    cholesterol = st.slider(
                        "Kolesterol Total (mg/dL)",
                        0, 620, key="wb_cholesterol",
                        help="Isi 0 jika belum pernah cek kolesterol.",
                    )
                    st.markdown(classify_chol_hint(cholesterol), unsafe_allow_html=True)

                sync_widget_key("wb", "max heart rate")
                max_hr = st.slider("Detak Jantung Saat Olahraga / Aktivitas Cepat (bpm)", 60, 210, key="wb_max heart rate")
                st.markdown(classify_hr_hint(max_hr, age), unsafe_allow_html=True)

                sync_widget_key("wb", "fasting blood sugar")
                fasting_bs = st.radio(
                    "Gula Darah Puasa",
                    options=[0, 1],
                    key="wb_fasting blood sugar",
                    horizontal=True,
                    format_func=lambda x: "Normal (≤ 120 mg/dL)" if x == 0 else "Tinggi (> 120 mg/dL)",
                )

            with st.container(border=True, key="card_basic_3"):
                st.markdown("<div class='card-label'>3 · CATATAN REKAM JANTUNG (EKG)</div>", unsafe_allow_html=True)
                default_ekg_idx = _ekg_choice_from_norm(p_cur)
                if "wb_ekg_choice" not in st.session_state:
                    st.session_state["wb_ekg_choice"] = default_ekg_idx

                ekg_choice = st.radio(
                    "Pilih kondisi yang sesuai dengan informasi dari dokter Anda:",
                    options=[0, 1, 2],
                    key="wb_ekg_choice",
                    format_func=lambda i: [
                        "Belum pernah EKG / Dokter menyatakan EKG normal",
                        "Dokter menyebut ada perubahan ringan / gelombang mendatar",
                        "Dokter menyebut ada penurunan segmen ST cukup jelas pada EKG",
                    ][i],
                )
                if ekg_choice != default_ekg_idx:
                    if ekg_choice == 0:
                        resting_ecg, oldpeak, st_slope = 0, 0.0, 1
                    elif ekg_choice == 1:
                        resting_ecg, oldpeak, st_slope = 1, 1.0, 2
                    else:
                        resting_ecg, oldpeak, st_slope = 1, 2.2, 2
                else:
                    resting_ecg = p_cur["resting ecg"]
                    oldpeak = p_cur["oldpeak"]
                    st_slope = p_cur["ST slope"]

        else:
            # ── INPUT SESUAI SURAT LAB & EKG DOKTER ───────────────────────────
            with st.container(border=True, key="card_full_1"):
                st.markdown("<div class='card-label'>1 · DATA DIRI &amp; GEJALA DADA</div>", unsafe_allow_html=True)
                r1c1, r1c2 = st.columns(2)
                with r1c1:
                    sync_widget_key("wf", "age")
                    age = st.slider("Usia Anda (tahun)", min_value=20, max_value=90, key="wf_age")
                    sync_widget_key("wf", "chest pain type")
                    chest_pain = st.selectbox(
                        "Tipe Keluhan Nyeri Dada",
                        options=[1, 2, 3, 4],
                        key="wf_chest pain type",
                        format_func=lambda x: CP_DOCTOR_LABELS[x],
                    )
                with r1c2:
                    sync_widget_key("wf", "sex")
                    sex = st.selectbox(
                        "Jenis Kelamin",
                        options=[1, 0],
                        key="wf_sex",
                        format_func=lambda x: "Laki-laki" if x == 1 else "Perempuan",
                    )
                    sync_widget_key("wf", "exercise angina")
                    exercise_angina = st.selectbox(
                        "Nyeri Dada Saat Uji Beban / Olahraga",
                        options=[0, 1],
                        key="wf_exercise angina",
                        format_func=lambda x: "Tidak Ada" if x == 0 else "Ya / Positif",
                    )

            with st.container(border=True, key="card_full_2"):
                st.markdown("<div class='card-label'>2 · HASIL TENSI &amp; LABORATORIUM</div>", unsafe_allow_html=True)
                r2c1, r2c2 = st.columns(2)
                with r2c1:
                    sync_widget_key("wf", "resting bp s")
                    resting_bp = st.slider("Tekanan Darah Sistolik (mmHg)", min_value=0, max_value=220, key="wf_resting bp s")
                    st.markdown(classify_bp_hint(resting_bp), unsafe_allow_html=True)
                with r2c2:
                    sync_widget_key("wf", "cholesterol")
                    cholesterol = st.slider("Kolesterol Total (mg/dL)", min_value=0, max_value=620, key="wf_cholesterol")
                    st.markdown(classify_chol_hint(cholesterol), unsafe_allow_html=True)

                sync_widget_key("wf", "fasting blood sugar")
                fasting_bs = st.radio(
                    "Gula Darah Puasa",
                    options=[0, 1],
                    key="wf_fasting blood sugar",
                    horizontal=True,
                    format_func=lambda x: "≤ 120 mg/dL (Normal)" if x == 0 else "> 120 mg/dL (Tinggi)",
                )

            with st.container(border=True, key="card_full_3"):
                st.markdown("<div class='card-label'>3 · HASIL REKAM JANTUNG (EKG &amp; TREADMILL)</div>", unsafe_allow_html=True)
                r3c1, r3c2 = st.columns(2)
                with r3c1:
                    sync_widget_key("wf", "max heart rate")
                    max_hr = st.slider("Detak Jantung Maksimum (bpm)", min_value=60, max_value=210, key="wf_max heart rate")
                    st.markdown(classify_hr_hint(max_hr, age), unsafe_allow_html=True)
                    sync_widget_key("wf", "resting ecg")
                    resting_ecg = st.selectbox(
                        "Hasil EKG Istirahat",
                        options=[0, 1, 2],
                        key="wf_resting ecg",
                        format_func=lambda x: ECG_LABELS[x],
                    )
                with r3c2:
                    sync_widget_key("wf", "oldpeak")
                    oldpeak = st.slider(
                        "Penurunan Segmen ST / Oldpeak (mm)",
                        min_value=-3.0, max_value=6.5, step=0.1, key="wf_oldpeak",
                    )
                    sync_widget_key("wf", "ST slope")
                    st_slope = st.selectbox(
                        "Arah Segmen ST Saat Latihan",
                        options=[1, 2, 3],
                        key="wf_ST slope",
                        format_func=lambda x: SLOPE_LABELS[x],
                    )

                st.markdown(build_svg_ekg_html(oldpeak, st_slope, max_hr), unsafe_allow_html=True)

        with st.expander("⚙️ Pengaturan Sensitivitas Skrining (Opsional untuk Dokter)", expanded=False):
            threshold = st.slider(
                "Batas Sensitivitas Deteksi (Default 0,35 agar gejala awal tidak terlewat)",
                min_value=0.25, max_value=0.65, step=0.05, key="inp_threshold",
            )

        updated_patient = normalize_patient_dict({
            "age": age,
            "sex": sex,
            "chest pain type": chest_pain,
            "resting bp s": resting_bp,
            "cholesterol": cholesterol,
            "fasting blood sugar": fasting_bs,
            "resting ecg": resting_ecg,
            "max heart rate": max_hr,
            "exercise angina": exercise_angina,
            "oldpeak": oldpeak,
            "ST slope": st_slope,
        })
        if updated_patient != st.session_state["patient_data"]:
            st.session_state["patient_data"] = updated_patient
            st.session_state["patient_meta"] = {"title": "Data Pemeriksaan Saya", "notice": ""}

    # ── EVALUASI PREDIKSI REAL-TIME ───────────────────────────────────────────
    raw_input = {
        "age": float(updated_patient["age"]),
        "sex": int(updated_patient["sex"]),
        "chest pain type": int(updated_patient["chest pain type"]),
        "resting bp s": float(updated_patient["resting bp s"]),
        "cholesterol": float(updated_patient["cholesterol"]),
        "fasting blood sugar": int(updated_patient["fasting blood sugar"]),
        "resting ecg": int(updated_patient["resting ecg"]),
        "max heart rate": float(updated_patient["max heart rate"]),
        "exercise angina": int(updated_patient["exercise angina"]),
        "oldpeak": float(updated_patient["oldpeak"]),
        "ST slope": int(updated_patient["ST slope"]),
    }

    try:
        res = predict(raw_input, threshold=float(threshold))
    except Exception as exc:
        with out_col:
            st.error(f"Gagal memproses evaluasi: {exc}")
        st.stop()

    prob_sakit = res["prob_sakit"]
    fe = res.get("engineered_features", {})
    findings = build_patient_findings(raw_input, fe)
    doc_points = build_doctor_discussion_points(raw_input, res)

    if prob_sakit >= max(0.65, float(threshold) + 0.25):
        zone_cls, zone_pill, zone_pill_cls, zone_color = (
            "res-high", "🔴 RISIKO TINGGI · SEGERA KONSULTASI DOKTER", "pill-crimson", "#DC2626"
        )
        zone_heading = "Indikasi Risiko Tinggi Penyakit Jantung"
        rekomendasi = (
            "Hasil pemeriksaan Anda memiliki kemiripan kuat dengan pola gangguan jantung koroner. "
            "<b>Segera bawa hasil ini ke dokter atau spesialis jantung (Sp.JP)</b> untuk pemeriksaan diagnostik pasti."
        )
    elif res["label"] == 1:
        zone_cls, zone_pill, zone_pill_cls, zone_color = (
            "res-warn", "🟡 PERLU PEMERIKSAAN KONFIRMASI DOKTER", "pill-gold", "#B45309"
        )
        zone_heading = "Ditemukan Tanda Risiko yang Perlu Dikonfirmasi"
        rekomendasi = (
            "Beberapa parameter Anda melewati batas aman skrining awal. "
            "<b>Jadwalkan konsultasi dokter</b> untuk memastikan apakah diperlukan rekam jantung ulang atau pemeriksaan lab lanjutan."
        )
    else:
        zone_cls, zone_pill, zone_pill_cls, zone_color = (
            "res-safe", "🟢 INDIKASI RISIKO RENDAH", "pill-emerald", "#0E8A5F"
        )
        zone_heading = "Risiko Penyakit Jantung Saat Ini Rendah"
        rekomendasi = (
            "Parameter yang Anda masukkan tidak mengarah pada tanda bahaya penyakit jantung koroner saat ini. "
            "Pertahankan pola hidup sehat dan tetap lakukan kontrol berkala bersama dokter."
        )

    # ── KOLOM KANAN: KESIMPULAN PASIEN & PENDAMPING DOKTER ────────────────────
    with out_col:
        with st.container(border=True, key="card_verdict_top"):
            st.markdown(
                f"""
<div class="result-banner {zone_cls}">
  <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.4rem;">
    <span class="ctx-pill {zone_pill_cls}">{zone_pill}</span>
    <span style="font-size:0.74rem;color:#5A6760;font-weight:600;">Pendamping Konsultasi Dokter</span>
  </div>
  <div class="res-title" style="color:{zone_color};">{zone_heading}</div>
  <div style="font-size:0.84rem;color:#374151;line-height:1.52;">{rekomendasi}</div>
</div>
""",
                unsafe_allow_html=True,
            )

            st.plotly_chart(
                build_risk_gauge(prob_sakit, float(threshold)),
                width="stretch",
                config={"displayModeBar": False},
            )

            report_html = generate_patient_report_html(
                raw_input, res, zone_heading, rekomendasi, findings, doc_points
            )
            st.download_button(
                "📄 Unduh Ringkasan Pemeriksaan untuk Dibawa ke Dokter",
                data=report_html.encode("utf-8"),
                file_name=f"ringkasan_jantung_{datetime.now().strftime('%Y%m%d_%H%M')}.html",
                mime="text/html",
                width="stretch",
            )

        # 3 Tab Fokus Pasien (Tanpa Jargon Teknis)
        sub_cause, sub_improve, sub_detail = st.tabs([
            "🔍 Penyebab & Diskusi Dokter",
            "🌱 Simulasi Perbaikan",
            "❤️ Detail Indikator Jantung",
        ])

        with sub_cause:
            # 1. Grafik Faktor Risiko Dua Arah yang Sudah Dirapikan Total
            df_imp = compute_local_feature_impacts(raw_input, prob_sakit)
            st.markdown(build_impact_card_html(df_imp), unsafe_allow_html=True)

            # 2. Ringkasan Kondisi Anda (Langsung ke Intinya)
            findings_html = "".join(
                f'<div class="factor-item factor-{k}"><span>{"🔴" if k=="risk" else ("🟡" if k=="warn" else "🟢")}</span><div>{t}</div></div>'
                for k, t in findings
            )
            st.markdown(
                f'<div class="card">'
                f'<div class="card-label">RINGKASAN KONDISI ANDA</div>'
                f'{findings_html}'
                f'</div>',
                unsafe_allow_html=True,
            )

            # 3. Poin Diskusi Saat Konsultasi Dokter (Alat Bantu Vonis Dokter)
            doc_html = "".join(
                f'<div class="doc-item"><span>💬</span><div>{pt.replace("**", "<b>", 1).replace("**", "</b>", 1).replace("**", "<b>", 1).replace("**", "</b>", 1)}</div></div>'
                for pt in doc_points
            )
            st.markdown(
                f'<div class="card">'
                f'<div class="card-label">HAL YANG DAPAT ANDA DISKUSIKAN DENGAN DOKTER</div>'
                f'{doc_html}'
                f'<div style="font-size:0.74rem;color:#6B7280;margin-top:0.45rem;">'
                f'Alat ini membantu Anda memahami faktor risiko sebagai pendamping, bukan pengganti vonis medis dokter.'
                f'</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

        with sub_improve:
            with st.container(border=True, key="card_whatif"):
                st.markdown("<div class='card-label'>SIMULASI JIKA KONDISI KESEHATAN DIPERBAIKI</div>", unsafe_allow_html=True)
                st.caption("Geser target di bawah untuk melihat estimasi penurunan risiko apabila tekanan darah, kolesterol, dan kebugaran jantung Anda terkontrol.")

                wc1, wc2 = st.columns(2)
                with wc1:
                    wi_bp = st.slider(
                        "Target Tekanan Darah (mmHg)",
                        90, 200,
                        value=min(120, int(raw_input["resting bp s"])) if raw_input["resting bp s"] > 125 else int(max(90, raw_input["resting bp s"])),
                        key="wi_bp",
                    )
                    wi_chol = st.slider(
                        "Target Kolesterol Total (mg/dL)",
                        120, 400,
                        value=min(185, int(raw_input["cholesterol"])) if raw_input["cholesterol"] > 195 else int(max(120, raw_input["cholesterol"])),
                        key="wi_chol",
                    )
                with wc2:
                    wi_hr = st.slider(
                        "Target Detak Jantung Olahraga (bpm)",
                        70, 200,
                        value=max(158, int(raw_input["max heart rate"])) if raw_input["max heart rate"] < 150 else int(raw_input["max heart rate"]),
                        key="wi_hr",
                    )
                    wi_ischemia = st.checkbox(
                        "Keluhan sesak/nyeri aktivitas & segmen ST teratasi lewat terapi dokter",
                        value=(raw_input["exercise angina"] == 1 or raw_input["ST slope"] != 1),
                        key="wi_isch",
                    )

                wi_input = dict(raw_input)
                wi_input["resting bp s"] = float(wi_bp)
                wi_input["cholesterol"] = float(wi_chol)
                wi_input["max heart rate"] = float(wi_hr)
                wi_input["fasting blood sugar"] = 0
                if wi_ischemia:
                    wi_input["exercise angina"] = 0
                    wi_input["oldpeak"] = min(0.2, float(raw_input["oldpeak"]))
                    wi_input["ST slope"] = 1

                wi_res = predict(wi_input, threshold=float(threshold))
                wi_prob = wi_res["prob_sakit"]
                delta_wi = (wi_prob - prob_sakit) * 100.0

                m1, m2, m3 = st.columns(3)
                m1.metric("Risiko Saat Ini", f"{prob_sakit*100:.1f}%")
                m2.metric("Estimasi Risiko Baru", f"{wi_prob*100:.1f}%", delta=f"{delta_wi:+.1f}%", delta_color="inverse")
                m3.metric("Kategori Baru", "Risiko Rendah" if wi_res["label"] == 0 else "Perlu Konfirmasi")

                if st.button("Terapkan Angka Ini ke Formulir Saya", key="btn_apply_wi", width="stretch"):
                    set_patient_state(wi_input, "Simulasi Perbaikan", "Nilai simulasi perbaikan diterapkan ke formulir.")
                    st.rerun()

        with sub_detail:
            with st.container(border=True, key="card_radar"):
                st.markdown("<div class='card-label'>PERBANDINGAN KONDISI ANDA DENGAN RATA-RATA PASIEN</div>", unsafe_allow_html=True)
                st.plotly_chart(
                    build_patient_radar(raw_input, fe),
                    width="stretch",
                    config={"displayModeBar": False},
                )

            ang_cp = fe.get("angina_cp_interaction", 0.0)
            st_isc = fe.get("st_ischemia_score", 0.0)
            fram   = fe.get("framingham_proxy_score", 0.0)
            hrr    = fe.get("hr_reserve_ratio", 0.0)
            rpp    = fe.get("rpp_index", 0.0)
            car    = fe.get("chol_age_ratio", 0.0)

            fe_cards = [
                ("Jumlah Faktor Risiko Utama", f"{fram:.0f} dari 5", "Rendah" if fram <= 1 else ("Sedang" if fram <= 2 else "Tinggi"), "pill-emerald" if fram <= 1 else ("pill-gold" if fram <= 2 else "pill-crimson"), "Usia ≥50, tensi ≥140, kolesterol ≥240, gula tinggi, laki-laki"),
                ("Kebugaran Detak Jantung", f"{hrr*100:.0f}%", "Baik" if hrr >= 0.85 else ("Cukup" if hrr >= 0.78 else "Rendah"), "pill-emerald" if hrr >= 0.85 else ("pill-gold" if hrr >= 0.78 else "pill-crimson"), "Pencapaian detak jantung dibanding target usia (ideal ≥85%)"),
                ("Indeks Beban Segmen ST", f"{st_isc:.2f}", "Normal" if st_isc < 1.0 else ("Perhatian" if st_isc < 2.5 else "Tinggi"), "pill-emerald" if st_isc < 1.0 else ("pill-gold" if st_isc < 2.5 else "pill-crimson"), "Gabungan kedalaman & kemiringan segmen ST pada EKG"),
                ("Beban Kerja Otot Jantung", f"{rpp:.1f}", "Wajar" if 12 <= rpp <= 24 else "Perhatian", "pill-emerald" if 12 <= rpp <= 24 else "pill-gold", "Perkalian tekanan darah & detak jantung saat beraktivitas"),
                ("Interaksi Gejala Aktivitas", f"{ang_cp:.1f}", "Aman" if ang_cp == 0 else "Aktif", "pill-emerald" if ang_cp == 0 else "pill-crimson", "Hubungan munculnya sesak/nyeri olahraga dengan keluhan dada"),
                ("Rasio Kolesterol per Usia", f"{car:.2f}", "Terkendali" if car < 4.5 else "Tinggi", "pill-emerald" if car < 4.5 else "pill-gold", "Proporsi kolesterol total dibandingkan usia Anda"),
            ]
            fe_html_grid = "<div style='display:grid;grid-template-columns:repeat(2,1fr);gap:0.65rem;'>"
            for fn, fv, ftag, fcls, fnote in fe_cards:
                fe_html_grid += (
                    f"<div class='fe-card' style='margin:0;'>"
                    f"<div class='fe-top'><span class='fe-name'>{fn}</span><span class='ctx-pill {fcls}' style='padding:0.1rem 0.48rem;font-size:0.68rem;'>{ftag}</span></div>"
                    f"<div class='fe-val'>{fv}</div>"
                    f"<div class='fe-note'>{fnote}</div>"
                    f"</div>"
                )
            fe_html_grid += "</div>"
            st.markdown(
                f"<div class='card'><div class='card-label'>INDIKATOR KESEHATAN JANTUNG TAMBAHAN</div>{fe_html_grid}</div>",
                unsafe_allow_html=True,
            )


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2: PANDUAN KONSULTASI & TENTANG ALAT BANTU
# ══════════════════════════════════════════════════════════════════════════════
elif st.session_state["active_tab"] == "Panduan":
    st.markdown(
        """
<span class="ctx-pill pill-emerald">💡 Panduan Penggunaan bagi Pasien</span>
<h2 class="section-title">Bagaimana Alat Ini Membantu Konsultasi Dokter Anda?</h2>
<p class="section-sub">
  CardioCDSS dirancang agar Anda lebih siap memahami angka pemeriksaan kesehatan jantung sebelum maupun sesudah bertemu dokter.
</p>
""",
        unsafe_allow_html=True,
    )

    g1, g2, g3 = st.columns(3, gap="medium")
    with g1:
        st.markdown(
            """
<div class="card" style="height:100%;">
  <div style="font-size:1.45rem;margin-bottom:0.35rem;">1️⃣</div>
  <div style="font-weight:700;font-size:1.02rem;margin-bottom:0.35rem;">Sebelum Bertemu Dokter</div>
  <div style="font-size:0.85rem;color:#5A6760;line-height:1.55;">
    Masukkan keluhan dada, tekanan darah, dan hasil lab dasar Anda untuk mengetahui apakah gejala tersebut memerlukan pemeriksaan jantung segera.
  </div>
</div>
""",
            unsafe_allow_html=True,
        )
    with g2:
        st.markdown(
            """
<div class="card" style="height:100%;">
  <div style="font-size:1.45rem;margin-bottom:0.35rem;">2️⃣</div>
  <div style="font-weight:700;font-size:1.02rem;margin-bottom:0.35rem;">Memahami Vonis &amp; Hasil EKG</div>
  <div style="font-size:0.85rem;color:#5A6760;line-height:1.55;">
    Jika dokter telah memberikan surat hasil lab atau EKG, gunakan pilihan <b>Sesuai Surat Lab &amp; EKG Dokter</b> untuk melihat faktor mana yang paling memengaruhi kondisi Anda.
  </div>
</div>
""",
            unsafe_allow_html=True,
        )
    with g3:
        st.markdown(
            """
<div class="card" style="height:100%;">
  <div style="font-size:1.45rem;margin-bottom:0.35rem;">3️⃣</div>
  <div style="font-weight:700;font-size:1.02rem;margin-bottom:0.35rem;">Bawa Ringkasan Saat Kontrol</div>
  <div style="font-size:0.85rem;color:#5A6760;line-height:1.55;">
    Unduh lembar ringkasan hasil evaluasi dan gunakan daftar pertanyaan yang tersedia agar konsultasi Anda bersama dokter lebih terarah.
  </div>
</div>
""",
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)
    st.markdown(
        """
<div class="card" style="background:#FFF5F5;border-color:#F8CACA;">
  <div class="card-label" style="color:#991B1B;">🚨 KAPAN HARUS SEGERA KE IGD RUMAH SAKIT?</div>
  <div style="font-size:0.87rem;color:#7F1D1D;line-height:1.6;">
    Jangan menunggu evaluasi mandiri apabila Anda mengalami <b>nyeri dada terasa ditekan benda berat lebih dari 15 menit</b>,
    menjalar ke lengan kiri, leher, rahang, atau punggung, disertai <b>keringat dingin, mual, pusing berputar, atau sesak napas mendadak</b>.
    Segera menuju Instalasi Gawat Darurat (IGD) terdekat.
  </div>
</div>
""",
        unsafe_allow_html=True,
    )

    if st.button("🩺 Kembali ke Cek Risiko Saya →", key="btn_back_check", type="primary"):
        st.session_state["active_tab"] = "Cek Risiko"
        st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3: DATA MEDIS (918 REKAM MEDIS KLINIS)
# ══════════════════════════════════════════════════════════════════════════════
elif st.session_state["active_tab"] == "Dataset":
    st.markdown(
        """
<span class="ctx-pill pill-emerald">📊 Basis Data Klinis</span>
<h2 class="section-title">Pola dari 918 Rekam Medis Pasien Jantung</h2>
<p class="section-sub">
  Evaluasi pada sistem ini dipelajari dari <b>918 rekam medis pasien terverifikasi</b> (Mendeley Data, CC BY 4.0) yang mencakup pemeriksaan tanda vital, laboratorium, dan uji EKG.
</p>
""",
        unsafe_allow_html=True,
    )

    n_pos = int((DF_CLEAN["target"] == 1).sum())
    n_neg = int((DF_CLEAN["target"] == 0).sum())

    st.markdown(
        f"""
<div class="kpi-grid">
  <div class="kpi-card">
    <div class="kpi-icon">🗂️</div>
    <div class="kpi-val">{len(DF_CLEAN):,}</div>
    <div class="kpi-desc">Total rekam medis unik</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-icon">🔴</div>
    <div class="kpi-val">{n_pos}</div>
    <div class="kpi-desc">Pasien terdiagnosis penyakit jantung ({n_pos/len(DF_CLEAN)*100:.1f}%)</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-icon">🟢</div>
    <div class="kpi-val">{n_neg}</div>
    <div class="kpi-desc">Pasien jantung sehat ({n_neg/len(DF_CLEAN)*100:.1f}%)</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-icon">🛡️</div>
    <div class="kpi-val">{BEST_METRICS.get('Recall', 0.9706)*100:.1f}%</div>
    <div class="kpi-desc">Tingkat keberhasilan deteksi kasus positif</div>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns([1.0, 1.35], gap="large")
    with c1:
        with st.container(border=True, key="card_ds_donut"):
            st.markdown("<div class='card-label'>PROPORSI PASIEN PADA REKAM MEDIS</div>", unsafe_allow_html=True)
            target_df = pd.DataFrame({
                "Kondisi": ["Terdiagnosis Jantung", "Jantung Sehat"],
                "Jumlah": [n_pos, n_neg],
                "Persen": [f"{n_pos/len(DF_CLEAN)*100:.1f}%", f"{n_neg/len(DF_CLEAN)*100:.1f}%"],
            })
            donut = (
                alt.Chart(target_df)
                .mark_arc(innerRadius=62, outerRadius=102)
                .encode(
                    theta=alt.Theta("Jumlah:Q"),
                    color=alt.Color(
                        "Kondisi:N",
                        scale=alt.Scale(
                            domain=["Terdiagnosis Jantung", "Jantung Sehat"],
                            range=["#DC2626", "#0E8A5F"],
                        ),
                        legend=alt.Legend(orient="bottom", title=None),
                    ),
                    tooltip=["Kondisi", "Jumlah", "Persen"],
                )
                .properties(height=255)
            )
            st.altair_chart(donut, width="stretch")

    with c2:
        with st.container(border=True, key="card_ds_cp"):
            st.markdown("<div class='card-label'>JUMLAH KASUS BERDASARKAN KELUHAN NYERI DADA</div>", unsafe_allow_html=True)
            cp_short = {
                1: "Nyeri Khas",
                2: "Nyeri Ringan",
                3: "Non-Jantung",
                4: "Tanpa Nyeri Khas",
            }
            cp_df = DF_CLEAN.copy()
            cp_df["Keluhan"] = cp_df["chest pain type"].map(cp_short)
            cp_df["Kondisi"] = cp_df["target"].map({1: "Sakit Jantung", 0: "Sehat"})
            cp_grp = cp_df.groupby(["Keluhan", "Kondisi"]).size().reset_index(name="Jumlah")
            bar_cp = (
                alt.Chart(cp_grp)
                .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5)
                .encode(
                    x=alt.X("Keluhan:N", title=None, axis=alt.Axis(labelAngle=0)),
                    y=alt.Y("Jumlah:Q", title="Jumlah Pasien"),
                    color=alt.Color(
                        "Kondisi:N",
                        scale=alt.Scale(domain=["Sakit Jantung", "Sehat"], range=["#DC2626", "#0E8A5F"]),
                        legend=alt.Legend(orient="bottom", title=None),
                    ),
                    xOffset="Kondisi:N",
                    tooltip=["Keluhan", "Kondisi", "Jumlah"],
                )
                .properties(height=255)
            )
            st.altair_chart(bar_cp, width="stretch")

    with st.container(border=True, key="card_ds_dist"):
        st.markdown("<div class='card-label'>PERBANDINGAN NILAI PEMERIKSAAN: JANTUNG SEHAT VS PENYAKIT JANTUNG</div>", unsafe_allow_html=True)
        explorable_cols = ["age", "resting bp s", "cholesterol", "max heart rate", "oldpeak"]
        ec1, ec2 = st.columns([1.05, 1.95], gap="large")
        with ec1:
            sel_col = st.selectbox(
                "Pilih Parameter Pemeriksaan",
                options=explorable_cols,
                index=3,
                format_func=lambda c: FEATURE_LABELS_PATIENT.get(c, c),
            )
            s0 = DF_FE_ALL[DF_FE_ALL["target"] == 0][sel_col]
            s1 = DF_FE_ALL[DF_FE_ALL["target"] == 1][sel_col]
            st.markdown(
                f"<div style='background:#FAF8F3;border:1px solid #E6E0D4;border-radius:14px;padding:0.8rem 0.95rem;margin-top:0.35rem;'>"
                f"<div style='font-size:0.84rem;'>🟢 <b>Rata-rata Pasien Sehat:</b> <code>{s0.median():.1f}</code></div>"
                f"<div style='margin-top:0.3rem;font-size:0.84rem;'>🔴 <b>Rata-rata Pasien Jantung:</b> <code>{s1.median():.1f}</code></div>"
                f"</div>",
                unsafe_allow_html=True,
            )
        with ec2:
            fig_dist = go.Figure()
            fig_dist.add_trace(go.Histogram(x=s0, name="Jantung Sehat", marker_color="#0E8A5F", opacity=0.68, nbinsx=26))
            fig_dist.add_trace(go.Histogram(x=s1, name="Penyakit Jantung", marker_color="#DC2626", opacity=0.68, nbinsx=26))
            fig_dist.update_layout(
                barmode="overlay",
                height=245,
                margin=dict(l=16, r=16, t=12, b=26),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                xaxis=dict(title=FEATURE_LABELS_PATIENT.get(sel_col, sel_col), gridcolor="#EFECE5"),
                yaxis=dict(title="Jumlah Pasien", gridcolor="#EFECE5"),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                font=dict(family="Plus Jakarta Sans", size=12),
            )
            st.plotly_chart(fig_dist, width="stretch", config={"displayModeBar": False})


# ══════════════════════════════════════════════════════════════════════════════
# TAB 4: AKURASI SISTEM AI & VALIDASI MEDIS
# ══════════════════════════════════════════════════════════════════════════════
elif st.session_state["active_tab"] == "Model Arena":
    st.markdown(
        f"""
<span class="ctx-pill pill-gold">🛡️ Transparansi &amp; Validasi Akurasi</span>
<h2 class="section-title">Seberapa Akurat Sistem Evaluasi Ini?</h2>
<p class="section-sub">
  Sistem dievaluasi pada 184 pasien uji independen dan menyeleksi model terbaik dari <b>{N_TOTAL_MODELS} pengujian algoritma</b> yang lulus uji bebas <i>overfitting</i>, dengan prioritas utama meminimalkan kasus penyakit jantung yang terlewat.
</p>
""",
        unsafe_allow_html=True,
    )

    def _get_row(df_src: pd.DataFrame, model_key: str) -> dict:
        if df_src.empty or model_key not in df_src["Model"].values:
            return {}
        return df_src[df_src["Model"] == model_key].iloc[0].to_dict()

    r_champ = _get_row(DF_EXP, BEST_MODEL_NAME)
    ov_champ = _get_row(DF_OVF, BEST_MODEL_NAME)

    g1, g2 = st.columns([1.2, 1.0], gap="large")
    with g1:
        st.markdown(
            f"""
<div class="champion-card">
  <div style="display:flex;justify-content:space-between;align-items:center;">
    <span class="champion-badge">★ MODEL EVALUASI AKTIF</span>
    <span style="font-size:0.78rem;opacity:0.92;">Tervalidasi Stabil ({ov_champ.get('Status', 'Good Fit')})</span>
  </div>
  <div style="font-family:'Playfair Display',Georgia,serif;font-size:1.32rem;font-weight:700;margin-top:0.5rem;">
    Support Vector Machine — Kernel RBF ({BEST_MODEL_NAME})
  </div>
  <div class="champion-big">{r_champ.get('Recall', 0.9706)*100:.1f}% <span style="font-size:0.95rem;font-weight:500;opacity:0.92;">Tingkat Deteksi Kasus Positif (Recall)</span></div>
  <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:0.6rem;margin-top:0.85rem;font-size:0.82rem;">
    <div><div style="opacity:0.8;">F1-Score</div><b>{r_champ.get('F1-Score', 0.8919)*100:.2f}%</b></div>
    <div><div style="opacity:0.8;">ROC-AUC</div><b>{r_champ.get('AUC-ROC', 0.9351)*100:.2f}%</b></div>
    <div><div style="opacity:0.8;">Kasus Terlewat</div><b>Hanya {int(r_champ.get('FN', 3))} dari 102 pasien</b></div>
  </div>
</div>
""",
            unsafe_allow_html=True,
        )

    with g2:
        st.markdown(
            f"""
<div class="card" style="height:100%;margin-bottom:0;">
  <div style="display:flex;justify-content:space-between;align-items:center;">
    <div class="card-label">HASIL UJI PADA 184 PASIEN</div>
    <span style="font-size:0.73rem;color:#5A6760;">Data Uji Independen</span>
  </div>
  <div class="cm-grid">
    <div class="cm-cell cm-tn"><div class="cm-num">{BEST_TN}</div><div class="cm-lbl">Sehat Terbaca Tepat</div></div>
    <div class="cm-cell cm-fp"><div class="cm-num">{BEST_FP}</div><div class="cm-lbl">Saran Cek Dini (FP)</div></div>
    <div class="cm-cell cm-fn"><div class="cm-num">{BEST_FN}</div><div class="cm-lbl">Kasus Terlewat (FN)</div></div>
    <div class="cm-cell cm-tp"><div class="cm-num">{BEST_TP}</div><div class="cm-lbl">Sakit Terdeteksi Tepat</div></div>
  </div>
</div>
""",
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:0.75rem'></div>", unsafe_allow_html=True)

    if not DF_EXP.empty and not DF_OVF.empty:
        merged_all = DF_EXP.merge(
            DF_OVF[["Model", "CV F1 Val", "CV F1 Std", "CV F1 Gap", "Status"]],
            on="Model",
            how="left",
        )
        with st.expander(f"📋 Lihat Tabel Lengkap Komparasi {N_TOTAL_MODELS} Model Machine Learning", expanded=False):
            show_cols = [
                "Model", "Skenario", "Clinical Score", "Acc Test", "Precision", "Recall",
                "F1-Score", "F2-Score", "AUC-ROC", "PR-AUC", "FN", "CV F1 Val", "Status",
            ]
            st.dataframe(
                merged_all[[c for c in show_cols if c in merged_all.columns]],
                width="stretch",
                hide_index=True,
            )

    with st.expander("📈 Galeri Kurva Evaluasi & Validasi Overfitting (300 DPI)", expanded=False):
        fig_tabs = st.tabs([
            "Validasi Overfitting",
            "Learning Curves",
            "Perbandingan Skenario",
            "Kurva ROC & PR",
            "Confusion Matrix",
        ])
        fig_files = [
            ("01_overfitting_train_cv_test.png", "Perbandingan performa latih, validasi silang, dan uji."),
            ("02_learning_curves.png", "Kurva pembelajaran 5-Fold Cross Validation."),
            ("03_scenario_ablation_comparison.png", "Perbandingan Skenario I, II, dan III."),
            ("04_roc_pr_curves.png", "Kurva ROC-AUC dan Precision-Recall."),
            ("05_confusion_matrix_best_model.png", "Detail Confusion Matrix model utama."),
        ]
        for ft, (fname, caption) in zip(fig_tabs, fig_files):
            with ft:
                fpath = os.path.join(FIGURES_DIR, fname)
                if os.path.exists(fpath):
                    st.image(fpath, caption=caption, width="stretch")

    with st.expander("📂 Uji Massal Rekam Medis (Upload CSV — Untuk Tenaga Medis / Peneliti)", expanded=False):
        bc1, bc2 = st.columns([1.2, 1.0])
        with bc1:
            uploaded_csv = st.file_uploader("Unggah CSV rekam medis", type=["csv"], label_visibility="collapsed")
        with bc2:
            if st.button("⚡ Uji Contoh 20 Rekam Medis", key="btn_batch_20", width="stretch"):
                st.session_state["batch_demo_df"] = DF_CLEAN.sample(20, random_state=42).reset_index(drop=True)

        batch_src = None
        if uploaded_csv is not None:
            batch_src = pd.read_csv(uploaded_csv)
        elif st.session_state["batch_demo_df"] is not None:
            batch_src = st.session_state["batch_demo_df"]

        if batch_src is not None and not batch_src.empty:
            req_cols = list(FEATURE_LABELS_PATIENT.keys())
            if all(c in batch_src.columns for c in req_cols):
                preds_rows = []
                for i_row, r_row in batch_src.head(200).iterrows():
                    d_in = {c: r_row[c] for c in req_cols}
                    p_out = predict(d_in, threshold=DEFAULT_THR)
                    item = {
                        "No": i_row + 1,
                        "Usia": int(float(d_in["age"])),
                        "Risiko (%)": round(p_out["prob_sakit"] * 100.0, 1),
                        "Hasil Evaluasi": "Perlu Konfirmasi" if p_out["label"] == 1 else "Risiko Rendah",
                    }
                    if "target" in batch_src.columns:
                        item["Diagnosis Medis"] = "Sakit" if int(float(r_row["target"])) == 1 else "Sehat"
                    preds_rows.append(item)
                st.dataframe(pd.DataFrame(preds_rows), width="stretch", hide_index=True)


# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown(
    """
<div class="app-footer">
  <div><b>CardioCDSS</b> — Alat Bantu Evaluasi Risiko Dini Penyakit Jantung &amp; Pendamping Konsultasi Dokter</div>
  <div style="margin-top:0.25rem;">
    Hasil evaluasi bersifat pendukung informasi (<i>second opinion</i>) dan tidak menggantikan pemeriksaan maupun diagnosis dokter.
  </div>
  <div style="margin-top:0.2rem;font-size:0.75rem;">
    Muhammad Syafiq Al Fajri (A11.2024.15698) · Universitas Dian Nuswantoro Semarang
  </div>
</div>
""",
    unsafe_allow_html=True,
)
