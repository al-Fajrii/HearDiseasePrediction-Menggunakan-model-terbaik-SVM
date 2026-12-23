"""
api/main.py
===========
FastAPI backend for CardioCDSS (Heart Disease Risk Evaluation & Doctor Consultation Companion).
Reuses the exact anti-data-leakage ML inference pipeline in src/predict.py and src/ml_core.py.

Run with:
    uvicorn api.main:app --reload --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import io
import json
import os
import sys
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

# ── Path setup ────────────────────────────────────────────────────────────────
API_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(API_DIR)
SRC_DIR = os.path.join(BASE_DIR, "src")
DATA_DIR = os.path.join(BASE_DIR, "data")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")
FIGURES_DIR = os.path.join(REPORTS_DIR, "figures")

if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from ml_core import ClinicalHeartFeatureEngineer, ENGINEERED_COLS, ZERO_IMPUTE_COLS
from predict import get_model_metadata, predict

# ── Clinical Labels & Reference Profiles ──────────────────────────────────────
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
HEALTHY_REFERENCE = {
    "age": 45.0,
    "sex": 0,
    "chest pain type": 2,
    "resting bp s": 118.0,
    "cholesterol": 188.0,
    "fasting blood sugar": 0,
    "resting ecg": 0,
    "max heart rate": 165.0,
    "exercise angina": 0,
    "oldpeak": 0.0,
    "ST slope": 1,
}

# ── Cached Data Loaders ───────────────────────────────────────────────────────
_data_cache: Dict[str, Any] = {}


def get_clean_dataset() -> pd.DataFrame:
    if "df_clean" not in _data_cache:
        path = os.path.join(DATA_DIR, "Heart_Disease_clean.csv")
        if os.path.exists(path):
            df = pd.read_csv(path)
        else:
            raw_path = os.path.join(DATA_DIR, "Heart_Disease.csv")
            df = pd.read_csv(raw_path, sep=";", encoding="latin1")
            if not pd.api.types.is_numeric_dtype(df["oldpeak"]):
                df["oldpeak"] = (
                    df["oldpeak"].astype(str).str.replace(",", ".", regex=False).astype(float)
                )
            df = df.drop_duplicates().reset_index(drop=True)
            for col in ZERO_IMPUTE_COLS:
                df.loc[df[col] <= 0, col] = np.nan
                df[col] = df[col].fillna(df[col].median())
        _data_cache["df_clean"] = df
    return _data_cache["df_clean"]


def get_fe_dataset() -> pd.DataFrame:
    if "df_fe" not in _data_cache:
        df = get_clean_dataset()
        _data_cache["df_fe"] = ClinicalHeartFeatureEngineer().fit_transform(df)
    return _data_cache["df_fe"]


def get_cohort_medians() -> Dict[str, Dict[str, float]]:
    if "cohort_medians" not in _data_cache:
        fe_df = get_fe_dataset()
        healthy = fe_df[fe_df["target"] == 0].median(numeric_only=True).to_dict()
        sick = fe_df[fe_df["target"] == 1].median(numeric_only=True).to_dict()
        _data_cache["cohort_medians"] = {
            "healthy": {k: float(v) for k, v in healthy.items()},
            "sick": {k: float(v) for k, v in sick.items()},
        }
    return _data_cache["cohort_medians"]


def get_experiment_tables():
    if "exp_tables" not in _data_cache:
        exp_path = os.path.join(REPORTS_DIR, "all_experiment_results.csv")
        ovf_path = os.path.join(REPORTS_DIR, "overfitting_validation.csv")
        aud_path = os.path.join(REPORTS_DIR, "audit_dataset.json")
        df_exp = pd.read_csv(exp_path) if os.path.exists(exp_path) else pd.DataFrame()
        df_ovf = pd.read_csv(ovf_path) if os.path.exists(ovf_path) else pd.DataFrame()
        audit = json.load(open(aud_path, encoding="utf-8")) if os.path.exists(aud_path) else {}
        _data_cache["exp_tables"] = (df_exp, df_ovf, audit)
    return _data_cache["exp_tables"]


# ── Pydantic Schemas ──────────────────────────────────────────────────────────
class PatientInput(BaseModel):
    age: float = Field(49, ge=20, le=90)
    sex: int = Field(0, ge=0, le=1)
    chest_pain_type: int = Field(3, ge=1, le=4)
    resting_bp_s: float = Field(160, ge=0, le=220)
    cholesterol: float = Field(242, ge=0, le=620)
    fasting_blood_sugar: int = Field(0, ge=0, le=1)
    resting_ecg: int = Field(0, ge=0, le=2)
    max_heart_rate: float = Field(152, ge=60, le=210)
    exercise_angina: int = Field(0, ge=0, le=1)
    oldpeak: float = Field(1.0, ge=-3.0, le=6.5)
    st_slope: int = Field(2, ge=1, le=3)
    threshold: Optional[float] = Field(None, ge=0.2, le=0.75)

    def to_raw_dict(self) -> Dict[str, Any]:
        return {
            "age": float(self.age),
            "sex": int(self.sex),
            "chest pain type": int(self.chest_pain_type),
            "resting bp s": float(self.resting_bp_s),
            "cholesterol": float(self.cholesterol),
            "fasting blood sugar": int(self.fasting_blood_sugar),
            "resting ecg": int(self.resting_ecg),
            "max heart rate": float(self.max_heart_rate),
            "exercise angina": int(self.exercise_angina),
            "oldpeak": float(self.oldpeak),
            "ST slope": int(self.st_slope),
        }


class SimulateRequest(BaseModel):
    base: PatientInput
    target_bp: float = Field(..., ge=80, le=220)
    target_chol: float = Field(..., ge=100, le=500)
    target_hr: float = Field(..., ge=60, le=210)
    resolve_ischemia: bool = True


# ── Domain Helpers ────────────────────────────────────────────────────────────
def format_patient_value(col: str, raw: Dict[str, Any]) -> str:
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


def compute_local_feature_impacts(raw_input: Dict[str, Any], base_prob: float) -> List[Dict[str, Any]]:
    rows = []
    for col, label_id in FEATURE_LABELS_PATIENT.items():
        alt_input = dict(raw_input)
        alt_input[col] = HEALTHY_REFERENCE[col]
        alt_prob = predict(alt_input)["prob_sakit"]
        delta_pct = (base_prob - alt_prob) * 100.0
        rows.append(
            {
                "feature": label_id,
                "column": col,
                "patient_value": format_patient_value(col, raw_input),
                "delta_pct": round(float(delta_pct), 1),
                "abs_delta": round(abs(float(delta_pct)), 2),
            }
        )
    rows.sort(key=lambda x: x["abs_delta"], reverse=True)
    active = [r for r in rows if r["abs_delta"] >= 0.2][:7]
    return active if active else rows[:5]


def build_patient_findings(raw: Dict[str, Any], fe: Dict[str, float]) -> List[Dict[str, str]]:
    items: List[Dict[str, str]] = []
    cp = raw["chest pain type"]
    ang = raw["exercise angina"]

    if cp == 4 and ang == 1:
        items.append(
            {
                "kind": "risk",
                "title": "Sesak / Berat Saat Aktivitas Meski Tanpa Nyeri Tajam",
                "detail": "Pola ini sering berkaitan dengan kurangnya aliran darah ke otot jantung saat bekerja lebih keras.",
            }
        )
    elif cp == 4:
        items.append(
            {
                "kind": "warn",
                "title": "Tanpa Nyeri Dada Khas",
                "detail": "Gangguan jantung koroner tidak selalu disertai nyeri dada tajam; banyak kasus terdeteksi justru dari hasil tensi, lab, dan EKG.",
            }
        )
    elif ang == 1:
        items.append(
            {
                "kind": "risk",
                "title": "Muncul Nyeri / Sesak Saat Aktivitas",
                "detail": "Menandakan jantung membutuhkan pasokan oksigen lebih banyak ketika Anda bergerak atau berolahraga.",
            }
        )
    else:
        items.append(
            {
                "kind": "good",
                "title": "Tidak Ada Keluhan Nyeri Saat Beraktivitas",
                "detail": "Jantung Anda merespons beban aktivitas harian tanpa keluhan angina.",
            }
        )

    oldp = raw["oldpeak"]
    slope = raw["ST slope"]
    slope_word = "Mendatar" if slope == 2 else "Menurun"
    if slope in (2, 3) and oldp >= 1.5:
        items.append(
            {
                "kind": "risk",
                "title": f"Perubahan Segmen ST pada EKG ({oldp:.1f} mm, {slope_word})",
                "detail": "Merupakan tanda penting adanya hambatan aliran darah koroner yang perlu dikonfirmasi dokter.",
            }
        )
    elif slope in (2, 3):
        items.append(
            {
                "kind": "warn",
                "title": f"Gelombang Segmen ST {slope_word}",
                "detail": "Pola rekaman jantung ini patut dikonsultasikan lebih lanjut kepada dokter.",
            }
        )
    else:
        items.append(
            {
                "kind": "good",
                "title": "Pola Segmen ST Normal (Menanjak)",
                "detail": "Gambaran listrik jantung saat aktivitas tidak menunjukkan penurunan segmen ST yang mengkhawatirkan.",
            }
        )

    bp = raw["resting bp s"]
    chol = raw["cholesterol"]
    if bp == 0 or chol == 0:
        items.append(
            {
                "kind": "warn",
                "title": "Sebagian Data Lab Belum Diisi",
                "detail": "Sistem memakai nilai rata-rata sementara. Lengkapi dengan angka tensi & kolesterol asli Anda untuk hasil lebih akurat.",
            }
        )
    else:
        if bp >= 140:
            items.append(
                {
                    "kind": "risk",
                    "title": f"Tekanan Darah Tinggi ({bp:.0f} mmHg)",
                    "detail": "Membuat otot jantung bekerja lebih berat memompa darah.",
                }
            )
        elif bp >= 130:
            items.append(
                {
                    "kind": "warn",
                    "title": f"Tekanan Darah Mulai Meningkat ({bp:.0f} mmHg)",
                    "detail": "Sebaiknya mulai kurangi konsumsi garam dan pantau berkala.",
                }
            )
        else:
            items.append(
                {
                    "kind": "good",
                    "title": f"Tekanan Darah Terjaga ({bp:.0f} mmHg)",
                    "detail": "Berada dalam batas aman.",
                }
            )

        if chol >= 240:
            items.append(
                {
                    "kind": "risk",
                    "title": f"Kolesterol Total Tinggi ({chol:.0f} mg/dL)",
                    "detail": "Berisiko memicu penumpukan plak pada pembuluh darah jantung.",
                }
            )
        elif chol >= 200:
            items.append(
                {
                    "kind": "warn",
                    "title": f"Kolesterol Cukup Tinggi ({chol:.0f} mg/dL)",
                    "detail": "Disarankan cek rincian kolesterol jahat (LDL) dan kolesterol baik (HDL).",
                }
            )
        else:
            items.append(
                {
                    "kind": "good",
                    "title": f"Kolesterol Terkendali ({chol:.0f} mg/dL)",
                    "detail": "Di bawah batas 200 mg/dL.",
                }
            )

    hr_ratio = fe.get("hr_reserve_ratio", 0.0)
    if hr_ratio < 0.78:
        items.append(
            {
                "kind": "warn",
                "title": f"Detak Jantung Puncak Cenderung Rendah ({raw['max heart rate']:.0f} bpm)",
                "detail": "Di bawah rata-rata kapasitas detak jantung untuk usia Anda.",
            }
        )
    elif hr_ratio >= 0.85:
        items.append(
            {
                "kind": "good",
                "title": f"Kebugaran Detak Jantung Baik ({raw['max heart rate']:.0f} bpm)",
                "detail": "Kapasitas detak jantung Anda sesuai dengan target usia.",
            }
        )

    if raw["fasting blood sugar"] == 1:
        items.append(
            {
                "kind": "warn",
                "title": "Gula Darah Puasa > 120 mg/dL",
                "detail": "Gula darah tinggi dapat mempercepat kekakuan pembuluh darah jantung.",
            }
        )

    return items


def build_doctor_discussion_points(raw: Dict[str, Any], label: int) -> List[str]:
    pts: List[str] = []
    if label == 1:
        pts.append(
            "Tanyakan kepada dokter apakah Anda memerlukan pemeriksaan lanjutan seperti EKG Treadmill (uji beban) atau Ekokardiografi (USG jantung) untuk memastikan kondisi pembuluh koroner."
        )
    if raw["ST slope"] in (2, 3) or raw["oldpeak"] >= 1.0:
        pts.append(
            f"Minta penjelasan dokter mengenai catatan segmen ST ({raw['oldpeak']:.1f} mm, {SLOPE_LABELS[int(raw['ST slope'])]}) pada hasil EKG Anda."
        )
    if raw["chest pain type"] == 4 and label == 1:
        pts.append(
            "Sampaikan bahwa meski Anda tidak merasakan nyeri dada tajam, Anda ingin memastikan apakah ada tanda penyempitan pembuluh darah tanpa gejala (silent ischemia)."
        )
    if raw["resting bp s"] >= 135 or raw["cholesterol"] >= 220 or raw["fasting blood sugar"] == 1:
        pts.append(
            "Diskusikan target angka aman untuk tekanan darah, kolesterol LDL, dan gula darah, serta apakah cukup dengan perbaikan pola makan atau perlu obat rutin."
        )
    if not pts:
        pts.append(
            "Tanyakan jadwal pemeriksaan kesehatan rutin berikutnya (setiap 6–12 bulan) serta jenis olahraga yang paling sesuai untuk menjaga kesehatan jantung Anda."
        )
    return pts


def build_radar_data(raw: Dict[str, Any], fe: Dict[str, float]) -> List[Dict[str, Any]]:
    axes = [
        "Usia",
        "Tekanan Darah",
        "Kolesterol",
        "Rendahnya HR",
        "Penurunan ST",
        "Akumulasi Risiko",
    ]

    def _norm(age_v: float, bp_v: float, chol_v: float, hr_v: float, oldp_v: float, fram_v: float) -> List[float]:
        bp_eff = 130.0 if bp_v <= 0 else bp_v
        chol_eff = 238.0 if chol_v <= 0 else chol_v
        return [
            round(float(np.clip((age_v - 25.0) / 55.0 * 100.0, 0, 100)), 1),
            round(float(np.clip((bp_eff - 90.0) / 100.0 * 100.0, 0, 100)), 1),
            round(float(np.clip((chol_eff - 120.0) / 260.0 * 100.0, 0, 100)), 1),
            round(float(np.clip((200.0 - hr_v) / 130.0 * 100.0, 0, 100)), 1),
            round(float(np.clip(max(0.0, oldp_v) / 4.0 * 100.0, 0, 100)), 1),
            round(float(np.clip(fram_v / 5.0 * 100.0, 0, 100)), 1),
        ]

    medians = get_cohort_medians()
    h_med = medians["healthy"]
    s_med = medians["sick"]

    p_vals = _norm(
        raw["age"],
        raw["resting bp s"],
        raw["cholesterol"],
        raw["max heart rate"],
        raw["oldpeak"],
        fe.get("framingham_proxy_score", 0.0),
    )
    h_vals = _norm(
        h_med["age"],
        h_med["resting bp s"],
        h_med["cholesterol"],
        h_med["max heart rate"],
        h_med["oldpeak"],
        h_med["framingham_proxy_score"],
    )
    s_vals = _norm(
        s_med["age"],
        s_med["resting bp s"],
        s_med["cholesterol"],
        s_med["max heart rate"],
        s_med["oldpeak"],
        s_med["framingham_proxy_score"],
    )

    return [
        {
            "metric": axes[i],
            "patient": p_vals[i],
            "healthy": h_vals[i],
            "sick": s_vals[i],
        }
        for i in range(len(axes))
    ]


# ── FastAPI App ───────────────────────────────────────────────────────────────
app = FastAPI(
    title="CardioCDSS ML API",
    description="Inference and clinical analytics API for Heart Disease Risk CDSS",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health_check():
    meta = get_model_metadata()
    df_clean = get_clean_dataset()
    return {
        "status": "ok",
        "best_model": meta.get("best_model", "S1_SVM"),
        "best_model_scenario": meta.get("best_model_scenario", "Skenario I"),
        "decision_threshold": float(meta.get("decision_threshold", 0.35)),
        "best_metrics": meta.get("best_metrics", {}),
        "dataset_records": int(len(df_clean)),
    }


@app.post("/api/predict")
def predict_patient(payload: PatientInput):
    raw_input = payload.to_raw_dict()
    res = predict(raw_input, threshold=payload.threshold)
    prob_sakit = res["prob_sakit"]
    threshold = res["threshold"]
    fe = res.get("engineered_features", {})

    if prob_sakit >= max(0.65, threshold + 0.25):
        zone = "high"
        zone_pill = "RISIKO TINGGI · SEGERA KONSULTASI DOKTER"
        zone_heading = "Indikasi Risiko Tinggi Penyakit Jantung"
        recommendation = (
            "Hasil pemeriksaan Anda memiliki kemiripan kuat dengan pola gangguan jantung koroner. "
            "Segera bawa hasil ini ke dokter atau spesialis jantung (Sp.JP) untuk pemeriksaan diagnostik pasti."
        )
    elif res["label"] == 1:
        zone = "warn"
        zone_pill = "PERLU PEMERIKSAAN KONFIRMASI DOKTER"
        zone_heading = "Ditemukan Tanda Risiko yang Perlu Dikonfirmasi"
        recommendation = (
            "Beberapa parameter Anda melewati batas aman skrining awal. "
            "Jadwalkan konsultasi dokter untuk memastikan apakah diperlukan rekam jantung ulang atau pemeriksaan lab lanjutan."
        )
    else:
        zone = "safe"
        zone_pill = "INDIKASI RISIKO RENDAH"
        zone_heading = "Risiko Penyakit Jantung Saat Ini Rendah"
        recommendation = (
            "Parameter yang Anda masukkan tidak mengarah pada tanda bahaya penyakit jantung koroner saat ini. "
            "Pertahankan pola hidup sehat dan tetap lakukan kontrol berkala bersama dokter."
        )

    return {
        "label": res["label"],
        "prob_sehat": res["prob_sehat"],
        "prob_sakit": prob_sakit,
        "threshold": threshold,
        "model_name": res["model_name"],
        "zone": zone,
        "zone_pill": zone_pill,
        "zone_heading": zone_heading,
        "recommendation": recommendation,
        "engineered_features": fe,
        "impacts": compute_local_feature_impacts(raw_input, prob_sakit),
        "findings": build_patient_findings(raw_input, fe),
        "doctor_points": build_doctor_discussion_points(raw_input, res["label"]),
        "radar": build_radar_data(raw_input, fe),
    }


@app.post("/api/simulate")
def simulate_improvement(payload: SimulateRequest):
    base_raw = payload.base.to_raw_dict()
    base_res = predict(base_raw, threshold=payload.base.threshold)

    sim_raw = dict(base_raw)
    sim_raw["resting bp s"] = float(payload.target_bp)
    sim_raw["cholesterol"] = float(payload.target_chol)
    sim_raw["max heart rate"] = float(payload.target_hr)
    sim_raw["fasting blood sugar"] = 0
    if payload.resolve_ischemia:
        sim_raw["exercise angina"] = 0
        sim_raw["oldpeak"] = min(0.2, float(base_raw["oldpeak"]))
        sim_raw["ST slope"] = 1

    sim_res = predict(sim_raw, threshold=payload.base.threshold)
    delta_pct = (sim_res["prob_sakit"] - base_res["prob_sakit"]) * 100.0

    return {
        "base_prob": base_res["prob_sakit"],
        "sim_prob": sim_res["prob_sakit"],
        "delta_pct": round(float(delta_pct), 1),
        "sim_label": sim_res["label"],
        "sim_category": "Risiko Rendah" if sim_res["label"] == 0 else "Perlu Konfirmasi",
        "applied_values": {
            "resting_bp_s": int(round(sim_raw["resting bp s"])),
            "cholesterol": int(round(sim_raw["cholesterol"])),
            "max_heart_rate": int(round(sim_raw["max heart rate"])),
            "fasting_blood_sugar": int(sim_raw["fasting blood sugar"]),
            "exercise_angina": int(sim_raw["exercise angina"]),
            "oldpeak": round(float(sim_raw["oldpeak"]), 1),
            "st_slope": int(sim_raw["ST slope"]),
        },
    }


@app.get("/api/dataset-stats")
def dataset_stats():
    df = get_clean_dataset()
    df_fe = get_fe_dataset()
    meta = get_model_metadata()

    total = int(len(df))
    n_pos = int((df["target"] == 1).sum())
    n_neg = int((df["target"] == 0).sum())

    cp_short = {
        1: "Nyeri Khas",
        2: "Nyeri Ringan",
        3: "Non-Jantung",
        4: "Tanpa Nyeri Khas",
    }
    chest_pain_breakdown = []
    for code, label in cp_short.items():
        sub = df[df["chest pain type"] == code]
        chest_pain_breakdown.append(
            {
                "label": label,
                "sakit": int((sub["target"] == 1).sum()),
                "sehat": int((sub["target"] == 0).sum()),
            }
        )

    distributions = {}
    explorable = ["age", "resting bp s", "cholesterol", "max heart rate", "oldpeak"]
    for col in explorable:
        s0 = df_fe[df_fe["target"] == 0][col].dropna().to_numpy(dtype=float)
        s1 = df_fe[df_fe["target"] == 1][col].dropna().to_numpy(dtype=float)
        all_vals = df_fe[col].dropna().to_numpy(dtype=float)
        edges = np.linspace(float(all_vals.min()), float(all_vals.max()), 19)
        h0, _ = np.histogram(s0, bins=edges)
        h1, _ = np.histogram(s1, bins=edges)
        bins = []
        for i in range(len(edges) - 1):
            lo, hi = edges[i], edges[i + 1]
            lbl = f"{lo:.1f}" if col == "oldpeak" else f"{int(round(lo))}"
            bins.append(
                {
                    "bin": lbl,
                    "range": f"{lo:.1f}–{hi:.1f}" if col == "oldpeak" else f"{int(round(lo))}–{int(round(hi))}",
                    "sehat": int(h0[i]),
                    "sakit": int(h1[i]),
                }
            )
        distributions[col] = {
            "label": FEATURE_LABELS_PATIENT.get(col, col),
            "median_sehat": round(float(np.median(s0)), 1),
            "median_sakit": round(float(np.median(s1)), 1),
            "bins": bins,
        }

    return {
        "total": total,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "pct_pos": round(n_pos / total * 100.0, 1),
        "pct_neg": round(n_neg / total * 100.0, 1),
        "recall": float(meta.get("best_metrics", {}).get("Recall", 0.9706)),
        "chest_pain_breakdown": chest_pain_breakdown,
        "distributions": distributions,
    }


@app.get("/api/model-arena")
def model_arena():
    meta = get_model_metadata()
    df_exp, df_ovf, _ = get_experiment_tables()
    best_name = meta.get("best_model", "S1_SVM")

    champion = {
        "model": best_name,
        "scenario": meta.get("best_model_scenario", "Skenario I"),
        "recall": float(meta.get("best_metrics", {}).get("Recall", 0.9706)),
        "f1": float(meta.get("best_metrics", {}).get("F1-Score", 0.8919)),
        "roc_auc": float(meta.get("best_metrics", {}).get("AUC-ROC", 0.9351)),
        "acc_test": float(meta.get("best_metrics", {}).get("Acc Test", 0.8696)),
        "precision": float(meta.get("best_metrics", {}).get("Precision", 0.825)),
        "status": "Good Fit",
        "tp": 99,
        "tn": 61,
        "fp": 21,
        "fn": 3,
    }

    models_list = []
    if not df_exp.empty:
        merged = (
            df_exp.merge(
                df_ovf[["Model", "CV F1 Val", "CV F1 Std", "CV F1 Gap", "Status"]],
                on="Model",
                how="left",
            )
            if not df_ovf.empty
            else df_exp.copy()
        )
        if best_name in merged["Model"].values:
            row = merged[merged["Model"] == best_name].iloc[0]
            champion.update(
                {
                    "tp": int(row.get("TP", 99)),
                    "tn": int(row.get("TN", 61)),
                    "fp": int(row.get("FP", 21)),
                    "fn": int(row.get("FN", 3)),
                    "status": str(row.get("Status", "Good Fit")),
                }
            )
        for _, r in merged.iterrows():
            models_list.append(
                {
                    "model": str(r.get("Model", "")),
                    "nama": str(r.get("Nama", r.get("Model", ""))),
                    "scenario": str(r.get("Skenario", "")),
                    "clinical_score": round(float(r.get("Clinical Score", 0)), 4),
                    "acc_test": round(float(r.get("Acc Test", 0)), 4),
                    "bal_acc": round(float(r.get("Bal Acc", 0)), 4),
                    "precision": round(float(r.get("Precision", 0)), 4),
                    "recall": round(float(r.get("Recall", 0)), 4),
                    "f1": round(float(r.get("F1-Score", 0)), 4),
                    "f2": round(float(r.get("F2-Score", 0)), 4),
                    "mcc": round(float(r.get("MCC", 0)), 4),
                    "roc_auc": round(float(r.get("AUC-ROC", 0)), 4),
                    "pr_auc": round(float(r.get("PR-AUC", 0)), 4),
                    "tp": int(r.get("TP", 0)),
                    "tn": int(r.get("TN", 0)),
                    "fp": int(r.get("FP", 0)),
                    "fn": int(r.get("FN", 0)),
                    "f1_gap": round(float(r.get("F1 Gap", 0)), 4),
                    "cv_f1_val": round(float(r.get("CV F1 Val", 0)), 4) if pd.notna(r.get("CV F1 Val")) else None,
                    "status": str(r.get("Status", "N/A")) if pd.notna(r.get("Status")) else "N/A",
                }
            )

    figures_meta = [
        ("01_overfitting_train_cv_test.png", "Validasi Overfitting", "Perbandingan performa latih, validasi silang, dan uji."),
        ("02_learning_curves.png", "Learning Curves", "Kurva pembelajaran 5-Fold Cross Validation."),
        ("03_scenario_ablation_comparison.png", "Perbandingan Skenario", "Perbandingan Skenario I, II, dan III."),
        ("04_roc_pr_curves.png", "Kurva ROC & PR", "Kurva ROC-AUC dan Precision-Recall."),
        ("05_confusion_matrix_best_model.png", "Confusion Matrix", "Detail Confusion Matrix model utama."),
    ]
    figures = [
        {"filename": fn, "title": title, "caption": cap, "url": f"/api/ml/figures/{fn}"}
        for fn, title, cap in figures_meta
        if os.path.exists(os.path.join(FIGURES_DIR, fn))
    ]

    return {
        "total_models": len(models_list) or 23,
        "champion": champion,
        "models": models_list,
        "figures": figures,
    }


@app.get("/api/figures/{filename}")
def get_figure(filename: str):
    safe_name = os.path.basename(filename)
    fpath = os.path.join(FIGURES_DIR, safe_name)
    if not os.path.exists(fpath):
        raise HTTPException(status_code=404, detail="Figure not found")
    return FileResponse(fpath, media_type="image/png")


def _run_batch_df(df: pd.DataFrame) -> List[Dict[str, Any]]:
    meta = get_model_metadata()
    thr = float(meta.get("decision_threshold", 0.35))
    req_cols = list(FEATURE_LABELS_PATIENT.keys())
    missing = [c for c in req_cols if c not in df.columns]
    if missing:
        raise HTTPException(
            status_code=400,
            detail=f"Kolom CSV tidak lengkap. Kolom yang kurang: {', '.join(missing)}",
        )
    rows = []
    for idx, r in df.head(200).iterrows():
        d_in = {c: float(r[c]) if c in ("age", "resting bp s", "cholesterol", "max heart rate", "oldpeak") else int(round(float(r[c]))) for c in req_cols}
        out = predict(d_in, threshold=thr)
        item: Dict[str, Any] = {
            "no": len(rows) + 1,
            "age": int(round(d_in["age"])),
            "sex": "Laki-laki" if d_in["sex"] == 1 else "Perempuan",
            "bp": int(round(d_in["resting bp s"])),
            "cholesterol": int(round(d_in["cholesterol"])),
            "risk_pct": round(out["prob_sakit"] * 100.0, 1),
            "prediction": "Perlu Konfirmasi" if out["label"] == 1 else "Risiko Rendah",
            "label": out["label"],
        }
        if "target" in df.columns and pd.notna(r["target"]):
            actual = int(round(float(r["target"])))
            item["actual"] = "Sakit" if actual == 1 else "Sehat"
            item["correct"] = actual == out["label"]
        rows.append(item)
    return rows


@app.get("/api/batch-demo")
def batch_demo():
    df = get_clean_dataset().sample(20, random_state=42).reset_index(drop=True)
    return {"rows": _run_batch_df(df)}


@app.post("/api/batch-predict")
async def batch_predict(file: UploadFile = File(...)):
    content = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(content))
    except Exception:
        try:
            df = pd.read_csv(io.BytesIO(content), sep=";", encoding="latin1")
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Gagal membaca CSV: {exc}")
    return {"rows": _run_batch_df(df)}
