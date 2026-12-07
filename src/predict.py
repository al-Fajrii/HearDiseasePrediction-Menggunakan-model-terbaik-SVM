"""
predict.py
==========
Shared inference pipeline untuk sistem prediksi dini penyakit jantung (CDSS).
Digunakan oleh app_streamlit.py dan app_gradio.py.

Pipeline (identik dengan src/ml_core.py & src/train.py — anti data leakage):
  1. Imputasi nilai <= 0 tidak wajar (cholesterol, resting bp s) -> median X_train
  2. Capping outlier IQR Winsorizing (batas Q1 - 1.5*IQR, Q3 + 1.5*IQR dari X_train)
  3. Clinical Feature Engineering (6 fitur komposit kardiologi) jika aktif pada metadata
  4. One-Hot Encoding (drop_first=True) + Alignment kolom sesuai X_train
  5. StandardScaler (transform saja — load dari models/scaler.joblib)
  6. Prediksi probabilitas dengan model terbaik (Random Forest / XGBoost / SVM / Stacking)
     serta decision threshold tuning (default 0.35 untuk meminimalkan False Negative)

Jalankan `python src/train.py` terlebih dahulu untuk menghasilkan:
  - models/best_heart_disease_model.joblib
  - models/scaler.joblib
  - models/pipeline_meta.json
"""

import json
import os
import sys
from typing import Optional, Tuple

import joblib
import numpy as np
import pandas as pd

_SRC_DIR = os.path.dirname(os.path.abspath(__file__))
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from ml_core import ClinicalHeartFeatureEngineer, ENGINEERED_COLS

# ── Path default ──────────────────────────────────────────────────────────────
_BASE_DIR    = os.path.dirname(_SRC_DIR)
_MODEL_PATH  = os.path.join(_BASE_DIR, "models", "best_heart_disease_model.joblib")
_SCALER_PATH = os.path.join(_BASE_DIR, "models", "scaler.joblib")
_META_PATH   = os.path.join(_BASE_DIR, "models", "pipeline_meta.json")

# ── Cache (load sekali, pakai berkali-kali) ───────────────────────────────────
_cache: dict = {}


def reload_artifacts():
    """Bersihkan cache lalu muat ulang model, scaler, dan metadata pipeline."""
    _cache.clear()
    return _load_artifacts()


def _load_artifacts():
    """Muat model, scaler, dan metadata pipeline. Di-cache setelah load pertama."""
    if _cache:
        return _cache["model"], _cache["scaler"], _cache["meta"]

    for path in (_MODEL_PATH, _SCALER_PATH, _META_PATH):
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"File tidak ditemukan: {path}\n"
                "Pastikan sudah menjalankan `python src/train.py` terlebih dahulu."
            )

    model  = joblib.load(_MODEL_PATH)
    scaler = joblib.load(_SCALER_PATH)
    with open(_META_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)

    _cache["model"]  = model
    _cache["scaler"] = scaler
    _cache["meta"]   = meta
    return model, scaler, meta


def get_model_metadata() -> dict:
    """Kembalikan metadata model & pipeline (nama model, metrik, threshold, dll.)."""
    _, _, meta = _load_artifacts()
    return meta


def preprocess(
    raw_input: dict,
    return_engineered: bool = False,
) -> pd.DataFrame | Tuple[pd.DataFrame, dict]:
    """
    Terima dict nilai mentah (raw) dari user dan kembalikan DataFrame
    yang sudah siap diprediksi oleh model.

    Parameters
    ----------
    raw_input : dict
        Kunci sesuai nama fitur asli dataset:
        age, sex, chest pain type, resting bp s, cholesterol,
        fasting blood sugar, resting ecg, max heart rate,
        exercise angina, oldpeak, ST slope
    return_engineered : bool
        Jika True, kembalikan tuple (df_ready, engineered_features_dict).
    """
    _, scaler, meta = _load_artifacts()

    df = pd.DataFrame([raw_input])

    # Step 1 — Imputasi nilai <= 0 tidak wajar -> median dari X_train
    for col, median_val in meta["train_median"].items():
        df.loc[df[col] <= 0, col] = np.nan
        df[col] = df[col].fillna(median_val)

    # Step 2 — Capping outlier IQR Winsorizing (batas dari X_train)
    for col, (lo, hi) in meta["iqr_bounds"].items():
        df[col] = df[col].clip(lower=lo, upper=hi)

    # Normalisasi tipe kolom kategorikal ke integer agar nama kolom OHE persis (mis. 'sex_1', bukan 'sex_1.0')
    for col in meta["cat_cols"]:
        if col in df.columns:
            df[col] = df[col].astype(float).round().astype(int)

    # Step 3 — Clinical Feature Engineering (6 fitur komposit kardiologi)
    # Selalu dihitung untuk transparansi indikator klinis di UI CDSS;
    # hanya disertakan ke matriks fitur model apabila model aktif menggunakan FE.
    fe = ClinicalHeartFeatureEngineer()
    df_fe = fe.transform(df)
    engineered_dict = {
        col: round(float(df_fe[col].iloc[0]), 4)
        for col in ENGINEERED_COLS
        if col in df_fe.columns
    }
    if meta.get("use_feature_engineering", False):
        df = df_fe

    # Step 4 — One-Hot Encoding (WAJIB drop_first=False pada input inferensi tunggal
    # agar kategori aktif tidak ter-drop, lalu diselaraskan tepat ke expected_cols hasil drop_first=True saat training)
    df_enc = pd.get_dummies(df, columns=meta["cat_cols"], drop_first=False, dtype=int)

    # Step 5 — Alignment kolom (urutan harus sama persis dengan X_train)
    for col in meta["expected_cols"]:
        if col not in df_enc.columns:
            df_enc[col] = 0
    df_enc = df_enc[meta["expected_cols"]].astype(float)

    # Step 6 — StandardScaler (fit murni pada X_train)
    df_enc[meta["scale_cols"]] = scaler.transform(df_enc[meta["scale_cols"]])

    if return_engineered:
        return df_enc, engineered_dict
    return df_enc


def predict(raw_input: dict, threshold: Optional[float] = None) -> dict:
    """
    Prediksi risiko penyakit jantung dari nilai mentah.

    Parameters
    ----------
    raw_input : dict
        Nilai fitur mentah (lihat preprocess()).
    threshold : float, optional
        Ambang batas probabilitas keputusan (default: 0.35 sesuai Bab 4.3 Proposal
        agar lebih sensitif mendeteksi pasien berisiko tinggi / meminimalkan FN).

    Returns
    -------
    dict dengan kunci:
        - label               : int   (0=Sehat, 1=Sakit)
        - prob_sehat          : float (probabilitas kelas 0)
        - prob_sakit          : float (probabilitas kelas 1)
        - threshold           : float (ambang keputusan yang dipakai)
        - keterangan          : str   (teks ringkas untuk UI)
        - engineered_features : dict  (6 indikator komposit kardiologi)
        - model_name          : str   (nama model terbaik yang aktif)
    """
    model, _, meta = _load_artifacts()
    X, engineered_dict = preprocess(raw_input, return_engineered=True)

    proba = model.predict_proba(X)[0]

    # Threshold moving (0.35–0.45) untuk meningkatkan sensitivitas deteksi risiko
    active_threshold = (
        float(threshold)
        if threshold is not None
        else float(meta.get("decision_threshold", 0.35))
    )
    label = 1 if proba[1] >= active_threshold else 0

    if label == 1:
        keterangan = (
            "⚠️ Pasien diprediksi BERISIKO penyakit jantung.\n"
            f"Probabilitas risiko: {proba[1]*100:.1f}% (ambang klinis: {active_threshold*100:.0f}%).\n"
            "→ Disarankan pemeriksaan konfirmasi lanjutan (EKG treadmill, ekokardiografi, konsultasi kardiologi)."
        )
    else:
        keterangan = (
            "✅ Pasien diprediksi TIDAK berisiko penyakit jantung.\n"
            f"Probabilitas sehat: {proba[0]*100:.1f}% (probabilitas risiko: {proba[1]*100:.1f}%).\n"
            "→ Tetap lakukan pemantauan rutin tekanan darah, profil lipid, dan gaya hidup sehat."
        )

    return {
        "label"              : label,
        "prob_sehat"         : float(proba[0]),
        "prob_sakit"         : float(proba[1]),
        "threshold"          : active_threshold,
        "keterangan"         : keterangan,
        "engineered_features": engineered_dict,
        "model_name"         : meta.get("best_model", "Best Model"),
        "best_metrics"       : meta.get("best_metrics", {}),
    }
