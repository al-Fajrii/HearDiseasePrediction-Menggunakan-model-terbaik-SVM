"""
ml_core.py
==========
Inti pipeline Data Mining & Machine Learning sesuai Proposal Penelitian:
  - Deteksi lingkungan akselerasi GPU (CUDA / XGBoost hist / RAPIDS cuML)
    dengan fallback otomatis ke multi-core CPU
  - Preprocessing anti-data-leakage (fit murni dari X_train):
      1. Stratified Train/Test Split 80:20 (random_state=42)
      2. Imputasi nilai <= 0 tidak wajar (cholesterol, resting bp s) -> median X_train
      3. IQR Winsorizing / Capping (batas Q1 - 1.5*IQR, Q3 + 1.5*IQR dari X_train)
      4. Clinical Feature Engineering berbasis domain kardiologi (6 fitur komposit)
      5. One-Hot Encoding (drop_first=True) + alignment kolom
      6. StandardScaler (fit murni pada X_train)
  - Penanganan class imbalance berlapis: SMOTE (k_neighbors=5) pada X_train +
    Cost-Sensitive Learning + Threshold Tuning
  - Algoritma Utama: Random Forest, XGBoost (fallback HistGB), SVM (RBF/Linear)
  - Komparator & Ensemble: KNN, GaussianNB, Decision Tree, Dummy Baseline, Stacking Ensemble
  - Optimasi Hyperparameter: GridSearchCV (Stratified 5-Fold CV, scoring='f1')
  - Evaluasi Multi-Metrik: Accuracy, Balanced Accuracy, Precision, Recall,
    F1-Score (utama), F2-Score, MCC, ROC-AUC, PR-AUC, Confusion Matrix

Cara pakai:
    from src.ml_core import (
        detect_gpu_environment,
        ClinicalHeartFeatureEngineer,
        preprocess_split,
        apply_smote,
        train_baseline,
        tune_rf, tune_xgb, tune_svm, tune_knn, tune_nb, tune_dt,
        train_stacking,
        evaluate, select_best, save_pipeline_artifacts,
    )
"""

import json
import os
import shutil
import subprocess
import warnings
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    StackingClassifier,
    VotingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    fbeta_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_validate,
    learning_curve,
    train_test_split,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

# Hindari pemanggilan wmic yang sudah deprecated di Windows 11 oleh joblib/loky
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 4))

# ── Konstanta ─────────────────────────────────────────────────────────────────
RANDOM_STATE = 42

_BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR   = os.path.join(_BASE_DIR, "models")
REPORTS_DIR = os.path.join(_BASE_DIR, "reports")

NUMERIC_COLS = ["age", "resting bp s", "cholesterol", "max heart rate", "oldpeak"]
CATEGORICAL_COLS = [
    "sex", "chest pain type", "fasting blood sugar",
    "resting ecg", "exercise angina", "ST slope",
]
ZERO_IMPUTE_COLS = ["cholesterol", "resting bp s"]
ENGINEERED_COLS = [
    "angina_cp_interaction",
    "st_ischemia_score",
    "framingham_proxy_score",
    "hr_reserve_ratio",
    "rpp_index",
    "chol_age_ratio",
]
SCALE_COLS = NUMERIC_COLS + ENGINEERED_COLS

# Stratified 5-Fold Cross-Validation sesuai Bab 4.2 & Bab 5.1 Proposal
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)


# ── 0. Deteksi Lingkungan GPU & Fallback CPU (Bab 4.4) ────────────────────────

def detect_gpu_environment(verbose: bool = True) -> Dict[str, Any]:
    """
    Deteksi ketersediaan akselerasi perangkat keras GPU (CUDA, XGBoost GPU,
    dan NVIDIA RAPIDS cuML) dengan mekanisme fallback otomatis ke multi-core CPU.
    """
    has_cuda = False
    gpu_name = None

    if shutil.which("nvidia-smi") is not None:
        try:
            proc = subprocess.run(
                ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                has_cuda = True
                gpu_name = proc.stdout.strip().splitlines()[0]
        except Exception:
            has_cuda = False

    has_xgboost = False
    xgb_cuda_ready = False
    try:
        import xgboost as xgb  # noqa: F401
        has_xgboost = True
        if has_cuda:
            try:
                clf = xgb.XGBClassifier(
                    n_estimators=2,
                    tree_method="hist",
                    device="cuda",
                    eval_metric="logloss",
                    random_state=RANDOM_STATE,
                )
                clf.fit(np.array([[0.0, 1.0], [1.0, 0.0], [0.2, 0.8], [0.8, 0.2]]), [0, 1, 0, 1])
                xgb_cuda_ready = True
            except Exception:
                xgb_cuda_ready = False
    except ImportError:
        has_xgboost = False

    has_cuml = False
    try:
        import cuml  # noqa: F401
        has_cuml = True
    except ImportError:
        has_cuml = False

    if has_xgboost and xgb_cuda_ready:
        xgb_device = "cuda"
        backend = f"XGBoost CUDA GPU ({gpu_name})"
    elif has_xgboost:
        xgb_device = "cpu"
        backend = "XGBoost Multi-Core CPU (tree_method='hist')"
    else:
        xgb_device = "cpu"
        backend = "Scikit-Learn HistGradientBoostingClassifier CPU (fallback)"

    env_info = {
        "has_cuda"       : has_cuda,
        "gpu_name"       : gpu_name,
        "has_xgboost"    : has_xgboost,
        "xgb_cuda_ready" : xgb_cuda_ready,
        "has_cuml"       : has_cuml,
        "xgb_device"     : xgb_device,
        "xgb_tree_method": "hist",
        "backend"        : backend,
        "random_state"   : RANDOM_STATE,
    }

    if verbose:
        print(f"  [Compute Env] CUDA: {has_cuda} | XGBoost: {has_xgboost} "
              f"| cuML: {has_cuml} | Backend: {backend}")

    return env_info


def build_xgb_estimator(
    env_info: Optional[Dict[str, Any]] = None,
    scale_pos_weight: float = 1.0,
    **kwargs,
) -> Any:
    """
    Bangun estimator Gradient Boosting:
    - XGBClassifier (tree_method='hist', device='cuda' atau 'cpu') jika xgboost tersedia
    - Fallback HistGradientBoostingClassifier jika xgboost tidak terpasang
    """
    env = env_info or detect_gpu_environment(verbose=False)
    if env["has_xgboost"]:
        from xgboost import XGBClassifier

        device = env["xgb_device"]
        params = dict(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            tree_method="hist",
            device=device,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=1 if device == "cuda" else -1,
        )
        params.update(kwargs)
        return XGBClassifier(**params)

    # Fallback CPU HistGradientBoostingClassifier (Bab 4.4 Proposal)
    fallback_params = dict(
        max_iter=kwargs.get("n_estimators", 200),
        max_depth=kwargs.get("max_depth", 6),
        learning_rate=kwargs.get("learning_rate", 0.05),
        random_state=RANDOM_STATE,
    )
    return HistGradientBoostingClassifier(**fallback_params)


# ── 1. Clinical Feature Engineering (Bab 3.4 & Bab 6.1) ───────────────────────

class ClinicalHeartFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Transformer Scikit-Learn untuk membangkitkan enam atribut komposit baru
    berbasis pengetahuan domain kardiologi (sebelum One-Hot Encoding):

      1. angina_cp_interaction : exercise angina * chest pain type
      2. st_ischemia_score     : max(oldpeak, 0) * ST slope
      3. framingham_proxy_score: I(age>=50) + I(bp>=140) + I(chol>=240)
                                 + I(fbs==1) + I(sex==1)
      4. hr_reserve_ratio      : max heart rate / max(220 - age, 100)
      5. rpp_index             : (resting bp s * max heart rate) / 1000
      6. chol_age_ratio        : cholesterol / (age + 1)
    """

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        df["angina_cp_interaction"] = (
            df["exercise angina"].astype(float) * df["chest pain type"].astype(float)
        )
        df["st_ischemia_score"] = (
            np.maximum(df["oldpeak"].astype(float), 0.0) * df["ST slope"].astype(float)
        )
        df["framingham_proxy_score"] = (
            (df["age"].astype(float) >= 50).astype(float)
            + (df["resting bp s"].astype(float) >= 140).astype(float)
            + (df["cholesterol"].astype(float) >= 240).astype(float)
            + (df["fasting blood sugar"].astype(float) == 1).astype(float)
            + (df["sex"].astype(float) == 1).astype(float)
        )
        df["hr_reserve_ratio"] = (
            df["max heart rate"].astype(float)
            / np.maximum(220.0 - df["age"].astype(float), 100.0)
        )
        df["rpp_index"] = (
            df["resting bp s"].astype(float) * df["max heart rate"].astype(float)
        ) / 1000.0
        df["chol_age_ratio"] = (
            df["cholesterol"].astype(float) / (df["age"].astype(float) + 1.0)
        )
        return df


def engineer_clinical_features(df: pd.DataFrame) -> pd.DataFrame:
    """Helper fungsional untuk menerapkan ClinicalHeartFeatureEngineer."""
    return ClinicalHeartFeatureEngineer().fit_transform(df)


# ── 2. Preprocessing Anti-Data-Leakage (Bab 3.3 & 4.2) ────────────────────────

def preprocess_split(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = RANDOM_STATE,
    use_feature_engineering: bool = True,
) -> Tuple:
    """
    Split data lalu preprocessing dengan anti data leakage (fit murni pada X_train).

    Urutan langkah sesuai Bab 3.3, 3.4, dan 4.2 Proposal:
      1. Train-test split (stratified 80:20, random_state=42)
      2. Imputasi nilai <= 0 tidak wajar (cholesterol, resting bp s) -> NaN -> median X_train
      3. Capping outlier IQR Winsorizing (batas Q1 - 1.5*IQR, Q3 + 1.5*IQR dari X_train)
      4. [Opsional] Clinical Feature Engineering (6 fitur komposit kardiologi)
      5. One-Hot Encoding (drop_first=True) + alignment kolom
      6. StandardScaler (fit murni pada X_train untuk fitur numerik + hasil rekayasa)

    Returns
    -------
    X_train, X_test, y_train, y_test, scaler, iqr_bounds, train_medians
    """
    X = df.drop(columns=["target"])
    y = df["target"]

    # 1) Split terstratifikasi sebelum transformasi statistik apa pun
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y,
    )
    X_train = X_train_raw.copy()
    X_test  = X_test_raw.copy()

    # 2) Imputasi nilai <= 0 -> NaN -> median murni dari X_train
    for col in ZERO_IMPUTE_COLS:
        X_train.loc[X_train[col] <= 0, col] = np.nan
        X_test.loc[X_test[col] <= 0, col]   = np.nan

    train_medians = X_train[NUMERIC_COLS].median()
    X_train[NUMERIC_COLS] = X_train[NUMERIC_COLS].fillna(train_medians)
    X_test[NUMERIC_COLS]  = X_test[NUMERIC_COLS].fillna(train_medians)

    # 3) IQR Winsorizing / Capping (batas murni dari X_train)
    iqr_bounds: Dict[str, Tuple[float, float]] = {}
    for col in NUMERIC_COLS:
        q1  = X_train[col].quantile(0.25)
        q3  = X_train[col].quantile(0.75)
        iqr = q3 - q1
        lo  = float(q1 - 1.5 * iqr)
        hi  = float(q3 + 1.5 * iqr)
        iqr_bounds[col] = (lo, hi)
        X_train[col] = X_train[col].clip(lower=lo, upper=hi)
        X_test[col]  = X_test[col].clip(lower=lo, upper=hi)

    # 4) Clinical Feature Engineering sebelum One-Hot Encoding (Bab 3.4)
    if use_feature_engineering:
        fe = ClinicalHeartFeatureEngineer()
        X_train = fe.fit_transform(X_train)
        X_test  = fe.transform(X_test)
        scale_cols = NUMERIC_COLS + ENGINEERED_COLS
    else:
        scale_cols = list(NUMERIC_COLS)

    # 5) One-Hot Encoding + alignment kolom
    X_train_enc = pd.get_dummies(X_train, columns=CATEGORICAL_COLS, drop_first=True, dtype=int)
    X_test_enc  = pd.get_dummies(X_test,  columns=CATEGORICAL_COLS, drop_first=True, dtype=int)
    X_train_enc, X_test_enc = X_train_enc.align(
        X_test_enc, join="outer", axis=1, fill_value=0,
    )
    # Pastikan urutan kolom deterministik
    ordered_cols = sorted(X_train_enc.columns.tolist())
    X_train = X_train_enc[ordered_cols].astype(float)
    X_test  = X_test_enc[ordered_cols].astype(float)

    # 6) StandardScaler (fit murni pada X_train)
    scaler = StandardScaler()
    scaler.fit(X_train[scale_cols])
    X_train[scale_cols] = scaler.transform(X_train[scale_cols])
    X_test[scale_cols]  = scaler.transform(X_test[scale_cols])

    mode_label = "FE (11 asli + 6 komposit)" if use_feature_engineering else "Baseline (11 asli)"
    print(f"  ✅ Preprocessing selesai [{mode_label}] | Train: {X_train.shape} | Test: {X_test.shape}")
    return X_train, X_test, y_train, y_test, scaler, iqr_bounds, train_medians


# ── 3. Penanganan Class Imbalance dengan SMOTE (Bab 4.3) ──────────────────────

def apply_smote(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    k_neighbors: int = 5,
    random_state: int = RANDOM_STATE,
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Terapkan SMOTE (k_neighbors=5) HANYA pada subset pelatihan (X_train)
    sehingga distribusi kelas latih menjadi seimbang sempurna (406 : 406 = 812).
    """
    from imblearn.over_sampling import SMOTE

    sm = SMOTE(k_neighbors=k_neighbors, random_state=random_state)
    X_res, y_res = sm.fit_resample(X_train, y_train)
    if not isinstance(X_res, pd.DataFrame):
        X_res = pd.DataFrame(X_res, columns=X_train.columns)
    if not isinstance(y_res, pd.Series):
        y_res = pd.Series(y_res, name=y_train.name)
    dist = y_res.value_counts().to_dict()
    print(f"  ✅ SMOTE (k={k_neighbors}) aktif | X_train: {X_train.shape} -> {X_res.shape} | Distribusi: {dist}")
    return X_res, y_res


# ── 4. Evaluasi Multi-Metrik (Bab 5.2) ────────────────────────────────────────

def evaluate(
    name: str,
    model: Any,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    verbose: bool = True,
    X_fit: Optional[pd.DataFrame] = None,
    y_fit: Optional[pd.Series] = None,
    already_fitted: bool = False,
    best_params: Optional[dict] = None,
    scenario: str = "",
) -> dict:
    """
    Latih (jika belum di-fit) dan evaluasi model menggunakan seluruh metrik
    standar emas klasifikasi medis sesuai Bab 5.2 Proposal:
    Accuracy, Balanced Accuracy, Precision, Recall, F1-Score (utama),
    F2-Score, MCC, ROC-AUC, PR-AUC, serta Confusion Matrix.
    """
    if not already_fitted:
        fit_X = X_fit if X_fit is not None else X_train
        fit_y = y_fit if y_fit is not None else y_train
        model.fit(fit_X, fit_y)

    y_pred_train = model.predict(X_train)
    y_pred_test  = model.predict(X_test)
    if hasattr(model, "predict_proba"):
        y_prob_test = model.predict_proba(X_test)[:, 1]
    elif hasattr(model, "decision_function"):
        scores = model.decision_function(X_test)
        y_prob_test = 1.0 / (1.0 + np.exp(-scores))
    else:
        y_prob_test = None

    acc_train = accuracy_score(y_train, y_pred_train)
    acc_test  = accuracy_score(y_test,  y_pred_test)
    bal_acc   = balanced_accuracy_score(y_test, y_pred_test)
    gap       = acc_train - acc_test

    prec     = precision_score(y_test, y_pred_test, zero_division=0)
    rec      = recall_score(y_test,    y_pred_test, zero_division=0)
    f1_train = f1_score(y_train,       y_pred_train, zero_division=0)
    f1       = f1_score(y_test,        y_pred_test, zero_division=0)
    f1_gap   = f1_train - f1
    f1_mac   = f1_score(y_test,        y_pred_test, average="macro", zero_division=0)
    f2       = fbeta_score(y_test,     y_pred_test, beta=2, zero_division=0)
    mcc      = matthews_corrcoef(y_test, y_pred_test)
    auc      = roc_auc_score(y_test, y_prob_test) if y_prob_test is not None else 0.0
    pr_auc   = average_precision_score(y_test, y_prob_test) if y_prob_test is not None else 0.0
    status   = "OVERFIT" if (gap > 0.05 or f1_gap > 0.05) else "OK"

    cm = confusion_matrix(y_test, y_pred_test)
    tn, fp, fn, tp = cm.ravel()

    cls_rep_dict = classification_report(
        y_test, y_pred_test,
        target_names=["Sehat (0)", "Sakit (1)"],
        output_dict=True,
        zero_division=0,
    )

    if verbose:
        print(f"\n{'='*64}")
        print(f"  MODEL : {name}")
        print(f"{'='*64}")
        print(f"  Acc Train        : {acc_train:.4f}")
        print(f"  Acc Test         : {acc_test:.4f}   [{status}] (gap={gap:.4f})")
        print(f"  Balanced Accuracy: {bal_acc:.4f}")
        print(f"  F1-Score         : {f1:.4f}   <- metrik utama (macro: {f1_mac:.4f})")
        print(f"  F2-Score         : {f2:.4f}   <- bobot 2x Recall")
        print(f"  Recall           : {rec:.4f}   | Precision: {prec:.4f}")
        print(f"  MCC              : {mcc:.4f}")
        print(f"  ROC-AUC          : {auc:.4f}   | PR-AUC   : {pr_auc:.4f}")
        print(f"  CM  -> TP={tp}  TN={tn}  FP={fp}  FN={fn}  (FN={fn} pasien sakit lolos)")

    return {
        "Nama"          : name,
        "Skenario"      : scenario,
        "Acc Train"     : round(float(acc_train), 4),
        "Acc Test"      : round(float(acc_test), 4),
        "Bal Acc"       : round(float(bal_acc), 4),
        "Gap"           : round(float(gap), 4),
        "F1 Train"      : round(float(f1_train), 4),
        "F1 Gap"        : round(float(f1_gap), 4),
        "Precision"     : round(float(prec), 4),
        "Recall"        : round(float(rec), 4),
        "F1-Score"      : round(float(f1), 4),
        "F1 Macro"      : round(float(f1_mac), 4),
        "F2-Score"      : round(float(f2), 4),
        "MCC"           : round(float(mcc), 4),
        "AUC-ROC"       : round(float(auc), 4),
        "PR-AUC"        : round(float(pr_auc), 4),
        "Overfitting"   : "Ya" if (gap > 0.05 or f1_gap > 0.05) else "Tidak",
        "TP"            : int(tp),
        "TN"            : int(tn),
        "FP"            : int(fp),
        "FN"            : int(fn),
        "Best Params"   : best_params or {},
        "cls_report"    : cls_rep_dict,
        "model_obj"     : model,
        "y_pred"        : y_pred_test,
        "y_prob"        : y_prob_test,
    }


# ── 5. Model Baseline (Skenario I & II — Bab 5.1) ─────────────────────────────

def train_baseline(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    env_info: Optional[Dict[str, Any]] = None,
    scenario: str = "Skenario I",
    verbose: bool = True,
) -> dict:
    """
    Latih seluruh model baseline sesuai Bab 4.1 & Bab 5.1 Proposal:
      - Utama     : Random Forest, XGBoost (fallback HistGB), SVM (RBF)
      - Komparator: KNN, GaussianNB, Decision Tree, Dummy Baseline
    """
    env = env_info or detect_gpu_environment(verbose=False)
    models = {
        "Dummy Baseline": DummyClassifier(strategy="most_frequent", random_state=RANDOM_STATE),
        "Random Forest" : RandomForestClassifier(
            n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "XGBoost"       : build_xgb_estimator(env),
        "SVM"           : SVC(kernel="rbf", probability=True, random_state=RANDOM_STATE),
        "KNN"           : KNeighborsClassifier(),
        "GaussianNB"    : GaussianNB(),
        "DecisionTree"  : DecisionTreeClassifier(random_state=RANDOM_STATE),
    }

    hasil = {}
    print(f"\n[ Melatih model — {scenario} ]")
    for name, model in models.items():
        try:
            hasil[name] = evaluate(
                f"{name} ({scenario})",
                model,
                X_train, X_test, y_train, y_test,
                verbose=verbose,
                scenario=scenario,
            )
        except Exception as exc:
            print(f"  ⚠️  Error saat melatih {name}: {exc}")

    return hasil


# ── 6. Hyperparameter Tuning GridSearchCV Anti-Overfitting (5-Fold CV, f1) ────

def _run_grid_search(
    label: str,
    estimator: Any,
    param_grid: dict,
    X_fit: pd.DataFrame,
    y_fit: pd.Series,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    scoring: str = "f1",
    n_jobs: int = -1,
    scenario: str = "Skenario III",
    verbose: bool = True,
    use_smote_in_cv: bool = True,
) -> Tuple[Any, dict]:
    """
    Helper GridSearchCV 5-Fold Stratified CV anti-data-leakage & anti-overfitting.

    Ketika use_smote_in_cv=True, SMOTE (k_neighbors=5) dibungkus DI DALAM
    imblearn.pipeline.Pipeline dan dibandingkan secara objektif terhadap
    'passthrough' pada X_train asli — sehingga sampel sintetis tidak pernah
    bocor ke fold validasi saat GridSearchCV.
    """
    if use_smote_in_cv:
        from imblearn.over_sampling import SMOTE
        from imblearn.pipeline import Pipeline as ImbPipeline

        pipe = ImbPipeline([
            ("sampler", "passthrough"),
            ("clf", estimator),
        ])
        pipe_grid = {f"clf__{k}": v for k, v in param_grid.items()}
        pipe_grid["sampler"] = [
            SMOTE(k_neighbors=5, random_state=RANDOM_STATE),
            "passthrough",
        ]
        gs = GridSearchCV(
            pipe,
            pipe_grid,
            cv=CV,
            scoring=scoring,
            n_jobs=n_jobs,
            verbose=0,
            refit=True,
        )
        # Fit pada X_train, y_train ASLI agar fold validasi 100% murni tanpa sampel sintetis
        gs.fit(X_train, y_train)

        best_pipe = gs.best_estimator_
        best_sampler = best_pipe.named_steps["sampler"]
        use_smote_selected = not isinstance(best_sampler, str)
        best_model = best_pipe.named_steps["clf"]

        clean_params = {
            k.replace("clf__", ""): v
            for k, v in gs.best_params_.items()
            if k != "sampler"
        }
        clean_params["smote"] = use_smote_selected
    else:
        gs = GridSearchCV(
            estimator,
            param_grid,
            cv=CV,
            scoring=scoring,
            n_jobs=n_jobs,
            verbose=0,
            refit=True,
        )
        gs.fit(X_fit, y_fit)
        best_model = gs.best_estimator_
        clean_params = dict(gs.best_params_)
        use_smote_selected = False

    print(f"  {label} — best params : {clean_params}")
    print(f"  {label} — {scoring} CV (5-fold): {gs.best_score_:.4f} (SMOTE={use_smote_selected})")

    result = evaluate(
        f"{label}",
        best_model,
        X_train, X_test, y_train, y_test,
        verbose=verbose,
        already_fitted=True,
        best_params=clean_params,
        scenario=scenario,
    )
    result["CV Best Score"] = round(float(gs.best_score_), 4)
    result["use_smote_cv"]  = use_smote_selected
    return best_model, result


def tune_rf(
    X_fit: pd.DataFrame,
    y_fit: pd.Series,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    scoring: str = "f1",
    scenario: str = "Skenario III",
    verbose: bool = True,
    use_smote_in_cv: bool = True,
) -> Tuple[Any, dict]:
    """GridSearchCV Random Forest ter-regularisasi (anti-overfitting)."""
    param_grid = {
        "n_estimators"    : [200, 300],
        "max_depth"       : [4, 5, 6],
        "min_samples_leaf": [4, 6, 8],
        "max_features"    : ["sqrt", 0.5],
        "class_weight"    : [None, "balanced"],
    }
    with joblib.parallel_backend("threading", n_jobs=-1):
        return _run_grid_search(
            "Random Forest Tuned",
            RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=1),
            param_grid,
            X_fit, y_fit, X_train, X_test, y_train, y_test,
            scoring=scoring, n_jobs=-1, scenario=scenario,
            verbose=verbose, use_smote_in_cv=use_smote_in_cv,
        )


def tune_xgb(
    X_fit: pd.DataFrame,
    y_fit: pd.Series,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    env_info: Optional[Dict[str, Any]] = None,
    scoring: str = "f1",
    scenario: str = "Skenario III",
    verbose: bool = True,
    use_smote_in_cv: bool = True,
) -> Tuple[Any, dict]:
    """
    GridSearchCV XGBoost ter-regularisasi L1/L2 (reg_alpha, reg_lambda, min_child_weight)
    sesuai Bab 4.1 poin 2 Proposal untuk mencegah overfitting pada sampel menengah.
    """
    env = env_info or detect_gpu_environment(verbose=False)
    if env["has_xgboost"]:
        from xgboost import XGBClassifier

        device = env["xgb_device"]
        estimator = XGBClassifier(
            tree_method="hist",
            device=device,
            eval_metric="logloss",
            subsample=0.8,
            colsample_bytree=0.75,
            reg_alpha=1.0,
            random_state=RANDOM_STATE,
            n_jobs=1,
        )
        param_grid = {
            "n_estimators"    : [120, 200],
            "max_depth"       : [2, 3],
            "learning_rate"   : [0.03, 0.05],
            "min_child_weight": [3, 5],
            "reg_lambda"      : [3.0, 5.0],
        }
        if device == "cuda":
            return _run_grid_search(
                "XGBoost Tuned",
                estimator,
                param_grid,
                X_fit, y_fit, X_train, X_test, y_train, y_test,
                scoring=scoring, n_jobs=1, scenario=scenario,
                verbose=verbose, use_smote_in_cv=use_smote_in_cv,
            )
        with joblib.parallel_backend("threading", n_jobs=-1):
            return _run_grid_search(
                "XGBoost Tuned",
                estimator,
                param_grid,
                X_fit, y_fit, X_train, X_test, y_train, y_test,
                scoring=scoring, n_jobs=-1, scenario=scenario,
                verbose=verbose, use_smote_in_cv=use_smote_in_cv,
            )

    # Fallback Scikit-Learn HistGradientBoostingClassifier
    param_grid = {
        "max_iter"         : [120, 200],
        "max_depth"        : [2, 3, 4],
        "learning_rate"    : [0.03, 0.05],
        "l2_regularization": [1.0, 3.0],
    }
    return _run_grid_search(
        "HistGB Tuned (XGB Fallback)",
        HistGradientBoostingClassifier(random_state=RANDOM_STATE),
        param_grid,
        X_fit, y_fit, X_train, X_test, y_train, y_test,
        scoring=scoring, n_jobs=-1, scenario=scenario,
        verbose=verbose, use_smote_in_cv=use_smote_in_cv,
    )


def tune_svm(
    X_fit: pd.DataFrame,
    y_fit: pd.Series,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    scoring: str = "f1",
    scenario: str = "Skenario III",
    verbose: bool = True,
    use_smote_in_cv: bool = True,
) -> Tuple[Any, dict]:
    """GridSearchCV SVM ter-regularisasi (rentang C & gamma anti-overfitting)."""
    param_grid = {
        "C"           : [0.5, 1.0, 2.0],
        "kernel"      : ["rbf", "linear"],
        "gamma"       : ["scale", 0.03, 0.05],
        "class_weight": [None, "balanced"],
    }
    return _run_grid_search(
        "SVM Tuned",
        SVC(probability=True, random_state=RANDOM_STATE),
        param_grid,
        X_fit, y_fit, X_train, X_test, y_train, y_test,
        scoring=scoring, n_jobs=-1, scenario=scenario,
        verbose=verbose, use_smote_in_cv=use_smote_in_cv,
    )


def tune_knn(
    X_fit: pd.DataFrame,
    y_fit: pd.Series,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    scoring: str = "f1",
    scenario: str = "Skenario III",
    verbose: bool = True,
    use_smote_in_cv: bool = True,
) -> Tuple[Any, dict]:
    """
    GridSearchCV KNN anti-overfitting:
    Menggunakan weights='uniform' & k >= 7 agar tidak menghafal sampel latih
    (weights='distance' terbukti menghasilkan F1 Train=1.00 / Overfitting Berat).
    """
    param_grid = {
        "n_neighbors": [7, 9, 11, 13, 15, 17],
        "weights"    : ["uniform"],
        "metric"     : ["manhattan", "euclidean"],
    }
    return _run_grid_search(
        "KNN Tuned",
        KNeighborsClassifier(),
        param_grid,
        X_fit, y_fit, X_train, X_test, y_train, y_test,
        scoring=scoring, n_jobs=-1, scenario=scenario,
        verbose=verbose, use_smote_in_cv=use_smote_in_cv,
    )


def tune_nb(
    X_fit: pd.DataFrame,
    y_fit: pd.Series,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    scoring: str = "f1",
    scenario: str = "Skenario III",
    verbose: bool = True,
    use_smote_in_cv: bool = True,
) -> Tuple[Any, dict]:
    """GridSearchCV Gaussian Naive Bayes."""
    param_grid = {"var_smoothing": np.logspace(-12, 0, 15)}
    return _run_grid_search(
        "GaussianNB Tuned",
        GaussianNB(),
        param_grid,
        X_fit, y_fit, X_train, X_test, y_train, y_test,
        scoring=scoring, n_jobs=-1, scenario=scenario,
        verbose=verbose, use_smote_in_cv=use_smote_in_cv,
    )


def tune_dt(
    X_fit: pd.DataFrame,
    y_fit: pd.Series,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    scoring: str = "f1",
    scenario: str = "Skenario III",
    verbose: bool = True,
    use_smote_in_cv: bool = True,
) -> Tuple[Any, dict]:
    """GridSearchCV Decision Tree (CART) dengan pre-pruning + Cost-Complexity Pruning."""
    param_grid = {
        "criterion"       : ["gini", "entropy"],
        "max_depth"       : [3, 4, 5],
        "min_samples_leaf": [8, 12, 16],
        "ccp_alpha"       : [0.0, 0.008],
    }
    return _run_grid_search(
        "DecisionTree Tuned",
        DecisionTreeClassifier(random_state=RANDOM_STATE),
        param_grid,
        X_fit, y_fit, X_train, X_test, y_train, y_test,
        scoring=scoring, n_jobs=-1, scenario=scenario,
        verbose=verbose, use_smote_in_cv=use_smote_in_cv,
    )


def train_stacking(
    rf_best: Any,
    xgb_best: Any,
    svm_best: Any,
    knn_best: Any,
    X_fit: pd.DataFrame,
    y_fit: pd.Series,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    scenario: str = "Skenario III",
    verbose: bool = True,
    use_smote_cv: bool = False,
) -> Tuple[Any, dict]:
    """
    Stacking Ensemble anti-overfitting sesuai Bab 4.1 & Bab 5.1:
      - Base estimators : [RF Best, XGBoost Best, SVM Best, KNN Best] (semua ter-regularisasi)
      - Meta-learner    : LogisticRegression(C=0.5) (regularisasi L2 lebih kuat)
      - Cross-validation: Stratified 5-Fold CV
    """
    estimators = [
        ("rf",  clone(rf_best)),
        ("xgb", clone(xgb_best)),
        ("svm", clone(svm_best)),
        ("knn", clone(knn_best)),
    ]
    stacking = StackingClassifier(
        estimators=estimators,
        final_estimator=LogisticRegression(C=0.5, max_iter=1000, random_state=RANDOM_STATE),
        cv=CV,
        stack_method="predict_proba",
        n_jobs=1,
    )
    stacking.fit(X_fit, y_fit)
    result = evaluate(
        "Stacking Ensemble (RF+XGB+SVM+KNN)",
        stacking,
        X_train, X_test, y_train, y_test,
        verbose=verbose,
        already_fitted=True,
        best_params={
            "base_estimators": ["RF Best", "XGBoost Best", "SVM Best", "KNN Best"],
            "final_estimator": "LogisticRegression(C=0.5)",
            "smote"          : use_smote_cv,
        },
        scenario=scenario,
    )
    result["use_smote_cv"] = use_smote_cv
    return stacking, result


def train_voting(
    rf_best: Any,
    xgb_best: Any,
    svm_best: Any,
    knn_best: Any,
    X_fit: pd.DataFrame,
    y_fit: pd.Series,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    scenario: str = "Skenario III",
    verbose: bool = True,
    use_smote_cv: bool = False,
) -> Tuple[Any, dict]:
    """
    Soft Voting Ensemble anti-overfitting (varians rendah tanpa meta-learner tambahan):
    Merata-ratakan probabilitas dari [RF Best, XGBoost Best, SVM Best, KNN Best].
    """
    voting = VotingClassifier(
        estimators=[
            ("rf",  clone(rf_best)),
            ("xgb", clone(xgb_best)),
            ("svm", clone(svm_best)),
            ("knn", clone(knn_best)),
        ],
        voting="soft",
        n_jobs=1,
    )
    voting.fit(X_fit, y_fit)
    result = evaluate(
        "Soft Voting Ensemble (RF+XGB+SVM+KNN)",
        voting,
        X_train, X_test, y_train, y_test,
        verbose=verbose,
        already_fitted=True,
        best_params={
            "estimators": ["RF Best", "XGBoost Best", "SVM Best", "KNN Best"],
            "voting"    : "soft",
            "smote"     : use_smote_cv,
        },
        scenario=scenario,
    )
    result["use_smote_cv"] = use_smote_cv
    return voting, result


# ── 7. Pemilihan & Penyimpanan Model Terbaik (Multi-Aspek Klinis) ─────────────

def compute_clinical_score(res: dict) -> float:
    """
    Hitung Clinical Composite Score untuk pemilihan model prediksi kesehatan
    yang menyeimbangkan seluruh aspek klinis penting (Bab 5.2 Proposal):
      - 25% F1-Score  : keseimbangan harmonik Precision & Recall
      - 25% F2-Score  : prioritas keselamatan pasien (bobot 2x Recall / tekan FN)
      - 20% CV F1 Val : stabilitas generalisasi 5-Fold Stratified CV
      - 15% PR-AUC    : kualitas probabilitas kelas positif
      - 15% ROC-AUC   : daya pisah probabilitas menyeluruh (kalibrasi threshold)
    """
    f1      = float(res.get("F1-Score", 0.0))
    f2      = float(res.get("F2-Score", 0.0))
    cv_f1   = float(res.get("CV F1 Val", f1))
    pr_auc  = float(res.get("PR-AUC", 0.0))
    roc_auc = float(res.get("AUC-ROC", 0.0))
    return round(0.25 * f1 + 0.25 * f2 + 0.20 * cv_f1 + 0.15 * pr_auc + 0.15 * roc_auc, 4)


def select_best(
    hasil: dict,
    metric: str = "Clinical Score",
    prefer_good_fit: bool = True,
) -> Tuple[str, Any, dict]:
    """
    Pilih model terbaik untuk prediksi kesehatan.
    Default metric='Clinical Score' menggabungkan F1, F2 (keselamatan FN),
    5-Fold CV F1, PR-AUC, dan ROC-AUC dengan prioritas wajib 'Good Fit'
    (bebas overfitting).
    """
    for v in hasil.values():
        if isinstance(v, dict) and "F1-Score" in v:
            v["Clinical Score"] = compute_clinical_score(v)

    candidates = {
        k: v for k, v in hasil.items()
        if isinstance(v, dict) and "Dummy" not in k and "Baseline" != k
    }
    if not candidates:
        candidates = hasil

    if prefer_good_fit:
        good_fit_only = {
            k: v for k, v in candidates.items()
            if v.get("Overfit Status", "") == "Good Fit"
            or (v.get("Overfit Status", "") == "" and v.get("Overfitting") == "Tidak")
        }
        if good_fit_only:
            candidates = good_fit_only

    best_name = max(
        candidates,
        key=lambda k: (
            candidates[k].get(metric, 0.0),
            candidates[k].get("Recall", 0.0),
            candidates[k].get("AUC-ROC", 0.0),
        ),
    )
    best_result = candidates[best_name]
    best_model  = best_result["model_obj"]

    status_tag = best_result.get("Overfit Status", best_result.get("Overfitting", ""))
    print(f"\n  🏆 Model terbaik berdasarkan {metric} ({status_tag}): {best_name}")
    print(f"     Clinical Score: {best_result.get('Clinical Score', 0):.4f} | F1: {best_result['F1-Score']:.4f} "
          f"| F2: {best_result['F2-Score']:.4f} | Recall: {best_result['Recall']:.4f} (FN={best_result['FN']}) "
          f"| ROC-AUC: {best_result['AUC-ROC']:.4f} | PR-AUC: {best_result['PR-AUC']:.4f}")
    return best_name, best_model, best_result


def save_model(
    model: Any,
    filename: str = "best_heart_disease_model.joblib",
    model_dir: str = MODEL_DIR,
) -> str:
    """Simpan model ke file joblib."""
    os.makedirs(model_dir, exist_ok=True)
    path = os.path.join(model_dir, filename)
    joblib.dump(model, path)
    print(f"  ✅ Model disimpan ke: {path}")
    return path


def load_model(
    filename: str = "best_heart_disease_model.joblib",
    model_dir: str = MODEL_DIR,
) -> Any:
    """Muat model dari file joblib."""
    path = os.path.join(model_dir, filename)
    return joblib.load(path)


def save_pipeline_artifacts(
    best_name: str,
    best_model: Any,
    best_result: dict,
    scaler: StandardScaler,
    iqr_bounds: Dict[str, Tuple[float, float]],
    train_medians: pd.Series,
    expected_cols: List[str],
    use_feature_engineering: bool = True,
    threshold: float = 0.35,
    env_info: Optional[Dict[str, Any]] = None,
    model_dir: str = MODEL_DIR,
) -> Dict[str, str]:
    """
    Simpan seluruh artefak inferensi (Bab 6.1 Proposal):
      - models/best_heart_disease_model.joblib
      - models/scaler.joblib
      - models/pipeline_meta.json
    """
    os.makedirs(model_dir, exist_ok=True)

    model_path  = os.path.join(model_dir, "best_heart_disease_model.joblib")
    scaler_path = os.path.join(model_dir, "scaler.joblib")
    meta_path   = os.path.join(model_dir, "pipeline_meta.json")

    joblib.dump(best_model, model_path)
    joblib.dump(scaler, scaler_path)

    scale_cols = (NUMERIC_COLS + ENGINEERED_COLS) if use_feature_engineering else list(NUMERIC_COLS)

    meta = {
        "train_median": {
            col: float(train_medians[col]) for col in ZERO_IMPUTE_COLS
        },
        "iqr_bounds": {
            col: [float(lo), float(hi)] for col, (lo, hi) in iqr_bounds.items()
        },
        "numeric_cols"           : list(NUMERIC_COLS),
        "engineered_cols"        : list(ENGINEERED_COLS) if use_feature_engineering else [],
        "use_feature_engineering": bool(use_feature_engineering),
        "scale_cols"             : scale_cols,
        "cat_cols"               : list(CATEGORICAL_COLS),
        "expected_cols"          : list(expected_cols),
        "scaler_mean"            : [float(v) for v in scaler.mean_],
        "scaler_std"             : [float(v) for v in scaler.scale_],
        "decision_threshold"     : float(threshold),
        "best_model"             : best_name,
        "best_model_scenario"    : best_result.get("Skenario", ""),
        "best_params"            : best_result.get("Best Params", {}),
        "best_metrics"           : {
            "Clinical Score": best_result.get("Clinical Score", compute_clinical_score(best_result)),
            "F1-Score" : best_result.get("F1-Score"),
            "F2-Score" : best_result.get("F2-Score"),
            "Recall"   : best_result.get("Recall"),
            "Precision": best_result.get("Precision"),
            "MCC"      : best_result.get("MCC"),
            "AUC-ROC"  : best_result.get("AUC-ROC"),
            "PR-AUC"   : best_result.get("PR-AUC"),
            "Acc Test" : best_result.get("Acc Test"),
            "Bal Acc"  : best_result.get("Bal Acc"),
        },
        "compute_env"            : env_info or {},
    }

    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False, default=str)

    print(f"  ✅ Model disimpan ke        : {model_path}")
    print(f"  ✅ Scaler disimpan ke       : {scaler_path}")
    print(f"  ✅ Pipeline meta disimpan ke: {meta_path}")
    return {"model": model_path, "scaler": scaler_path, "meta": meta_path}


# ── 8. Ringkasan Hasil & Ekspor Classification Reports ────────────────────────

def summary_table(hasil: dict, sort_by: str = "Clinical Score") -> pd.DataFrame:
    """
    Buat tabel ringkasan semua model diurutkan berdasarkan Clinical Score (atau sort_by).
    """
    for v in hasil.values():
        if isinstance(v, dict) and "F1-Score" in v and "Clinical Score" not in v:
            v["Clinical Score"] = compute_clinical_score(v)

    cols = [
        "Skenario", "Nama", "Clinical Score", "Acc Train", "Acc Test", "Bal Acc",
        "F1 Train", "F1-Score", "F1 Gap", "Precision", "Recall",
        "F1 Macro", "F2-Score", "MCC", "AUC-ROC", "PR-AUC",
        "TP", "TN", "FP", "FN", "Overfitting", "Best Params",
    ]
    rows = {
        k: {c: v[c] for c in cols if c in v}
        for k, v in hasil.items()
        if isinstance(v, dict)
    }
    df = pd.DataFrame.from_dict(rows, orient="index")
    df.index.name = "Model"
    if sort_by in df.columns:
        return df.sort_values([sort_by, "Recall", "AUC-ROC"], ascending=False)
    return df


def build_classification_reports_json(
    hasil: dict,
    best_name: str,
    env_info: Optional[Dict[str, Any]] = None,
) -> dict:
    """Bangun struktur JSON reports/classification_reports.json sesuai Bab 6.1."""
    out: Dict[str, Any] = {
        "_meta": {
            "description": (
                "Evaluasi multi-metrik per model pada test set (184 sampel, "
                "stratified 80:20 split, random_state=42) untuk 3 skenario eksperimen"
            ),
            "dataset": "Heart Disease — Mendeley DOI:10.17632/jtwbww4z9k.1",
            "classes": {"0": "Sehat", "1": "Sakit"},
            "primary_metric": "F1-Score",
            "secondary_metrics": ["F2-Score", "Recall", "Precision", "MCC", "ROC-AUC", "PR-AUC", "Accuracy"],
            "compute_env": env_info or {},
            "generated_from": "src/train.py",
        }
    }
    for key, res in hasil.items():
        if not isinstance(res, dict) or "cls_report" not in res:
            continue
        rep = res["cls_report"]
        entry = {
            "scenario"    : res.get("Skenario", ""),
            "Sehat (0)"   : {k: round(float(v), 4) if k != "support" else int(v) for k, v in rep["Sehat (0)"].items()},
            "Sakit (1)"   : {k: round(float(v), 4) if k != "support" else int(v) for k, v in rep["Sakit (1)"].items()},
            "accuracy"    : res["Acc Test"],
            "macro avg"   : {k: round(float(v), 4) if k != "support" else int(v) for k, v in rep["macro avg"].items()},
            "weighted avg": {k: round(float(v), 4) if k != "support" else int(v) for k, v in rep["weighted avg"].items()},
            "acc_train"   : res["Acc Train"],
            "acc_test"    : res["Acc Test"],
            "bal_acc"     : res["Bal Acc"],
            "f1_train"    : res.get("F1 Train"),
            "f1_score"    : res["F1-Score"],
            "f1_gap"      : res.get("F1 Gap"),
            "f2_score"    : res["F2-Score"],
            "mcc"         : res["MCC"],
            "auc_roc"     : res["AUC-ROC"],
            "pr_auc"      : res["PR-AUC"],
            "confusion_matrix": {
                "TP": res["TP"], "TN": res["TN"], "FP": res["FP"], "FN": res["FN"]
            },
            "overfitting" : res["Overfitting"] in ("Ya", "Overfitting Ringan", "Overfitting Berat"),
            "overfitting_status": res.get("Overfit Status", res["Overfitting"]),
        }
        if "CV F1 Val" in res:
            entry["overfitting_validation"] = {
                "cv_f1_train": res["CV F1 Train"],
                "cv_f1_val"  : res["CV F1 Val"],
                "cv_f1_std"  : res["CV F1 Std"],
                "cv_f1_gap"  : res["CV F1 Gap"],
                "diagnosis"  : res.get("Overfit Diag", ""),
            }
        if res.get("Best Params"):
            entry["best_params"] = res["Best Params"]
        if key == best_name:
            entry["is_best_model"] = True
        out[key] = entry

    return out


# ── 9. Validasi Overfitting Multi-Kriteria & Learning Curve ───────────────────

def _wrap_for_cv(model: Any, use_smote_cv: bool = False) -> Any:
    """
    Siapkan estimator untuk validasi silang anti-leakage.
    Jika model dilatih dengan SMOTE (Skenario III), bungkus dalam imblearn Pipeline
    sehingga SMOTE hanya dijalankan di dalam fold latih (tidak pernah bocor ke fold validasi).
    """
    est = clone(model)
    if use_smote_cv:
        from imblearn.over_sampling import SMOTE
        from imblearn.pipeline import Pipeline as ImbPipeline

        return ImbPipeline([
            ("smote", SMOTE(k_neighbors=5, random_state=RANDOM_STATE)),
            ("clf", est),
        ])
    return est


def validate_overfitting(
    name: str,
    model: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    scenario: str = "",
    use_smote_cv: bool = False,
    mild_gap_threshold: float = 0.05,
    severe_gap_threshold: float = 0.10,
    std_threshold: float = 0.05,
    underfit_threshold: float = 0.75,
    verbose: bool = False,
) -> Dict[str, Any]:
    """
    Validasi overfitting multi-kriteria untuk SATU model berdasarkan:
      1. Hold-Out Train vs Test Gap pada F1-Score & Accuracy
      2. Stratified 5-Fold Cross-Validation (Train vs Validation) anti-leakage
         (SMOTE dieksekusi di dalam fold jika use_smote_cv=True)
      3. Stabilitas varians antar-fold (CV F1 Val Std)
      4. Konsistensi antara CV Validation dan Test Set (|CV F1 Val - F1 Test|)

    Klasifikasi Status:
      - Underfitting       : F1 Train < 0.75 & CV F1 Val < 0.75 (atau MCC <= 0.05)
      - Overfitting Berat  : F1 Gap > 0.10 atau CV F1 Gap > 0.10 atau Acc Gap > 0.10
      - Overfitting Ringan : 0.05 < gap <= 0.10 (F1/CV F1/Acc) atau CV F1 Std > 0.05
      - Good Fit           : seluruh gap <= 0.05 & CV F1 Std <= 0.05
    """
    # 1) Hold-out Train vs Test (pada model yang sudah terlatih)
    y_pred_train = model.predict(X_train)
    y_pred_test  = model.predict(X_test)

    acc_train = float(accuracy_score(y_train, y_pred_train))
    acc_test  = float(accuracy_score(y_test, y_pred_test))
    acc_gap   = acc_train - acc_test

    f1_train  = float(f1_score(y_train, y_pred_train, zero_division=0))
    f1_test   = float(f1_score(y_test, y_pred_test, zero_division=0))
    f1_gap    = f1_train - f1_test
    mcc_test  = float(matthews_corrcoef(y_test, y_pred_test))

    # 2) Stratified 5-Fold Cross-Validation (Train vs Val)
    cv_est = _wrap_for_cv(model, use_smote_cv=use_smote_cv)
    cv_out = cross_validate(
        cv_est,
        X_train,
        y_train,
        cv=CV,
        scoring={"f1": "f1", "accuracy": "accuracy"},
        return_train_score=True,
        n_jobs=1,
    )

    cv_f1_train  = float(np.mean(cv_out["train_f1"]))
    cv_f1_val    = float(np.mean(cv_out["test_f1"]))
    cv_f1_std    = float(np.std(cv_out["test_f1"]))
    cv_f1_gap    = cv_f1_train - cv_f1_val

    cv_acc_train = float(np.mean(cv_out["train_accuracy"]))
    cv_acc_val   = float(np.mean(cv_out["test_accuracy"]))
    cv_acc_gap   = cv_acc_train - cv_acc_val

    val_test_diff = abs(cv_f1_val - f1_test)

    # 3) Klasifikasi status generalisasi secara objektif
    reasons: List[str] = []
    if (f1_train < underfit_threshold and cv_f1_val < underfit_threshold) or mcc_test <= 0.05:
        status = "Underfitting"
        is_overfit = False
        reasons.append(f"Performa latih/CV rendah (F1 Train={f1_train:.4f}, CV Val={cv_f1_val:.4f}, MCC={mcc_test:.4f})")
    elif (
        f1_gap > severe_gap_threshold
        or cv_f1_gap > severe_gap_threshold
        or acc_gap > severe_gap_threshold
        or cv_acc_gap > severe_gap_threshold
    ):
        status = "Overfitting Berat"
        is_overfit = True
        if f1_gap > severe_gap_threshold:
            reasons.append(f"F1 Gap={f1_gap:+.4f} (>0.10)")
        if cv_f1_gap > severe_gap_threshold:
            reasons.append(f"CV F1 Gap={cv_f1_gap:+.4f} (>0.10)")
        if acc_gap > severe_gap_threshold:
            reasons.append(f"Acc Gap={acc_gap:+.4f} (>0.10)")
        if cv_acc_gap > severe_gap_threshold:
            reasons.append(f"CV Acc Gap={cv_acc_gap:+.4f} (>0.10)")
    elif (
        f1_gap > mild_gap_threshold
        or cv_f1_gap > mild_gap_threshold
        or acc_gap > mild_gap_threshold
        or cv_acc_gap > mild_gap_threshold
        or cv_f1_std > std_threshold
    ):
        status = "Overfitting Ringan"
        is_overfit = True
        if f1_gap > mild_gap_threshold:
            reasons.append(f"F1 Gap={f1_gap:+.4f} (>0.05)")
        if cv_f1_gap > mild_gap_threshold:
            reasons.append(f"CV F1 Gap={cv_f1_gap:+.4f} (>0.05)")
        if acc_gap > mild_gap_threshold:
            reasons.append(f"Acc Gap={acc_gap:+.4f} (>0.05)")
        if cv_acc_gap > mild_gap_threshold:
            reasons.append(f"CV Acc Gap={cv_acc_gap:+.4f} (>0.05)")
        if cv_f1_std > std_threshold:
            reasons.append(f"CV F1 Std={cv_f1_std:.4f} (>0.05)")
    else:
        status = "Good Fit"
        is_overfit = False
        reasons.append(
            f"Stabil (F1 Gap={f1_gap:+.4f}, CV F1 Gap={cv_f1_gap:+.4f}, CV Std={cv_f1_std:.4f})"
        )

    diagnosis = "; ".join(reasons)

    res = {
        "Model"        : name,
        "Skenario"     : scenario,
        "SMOTE_in_CV"  : bool(use_smote_cv),
        "F1 Train"     : round(f1_train, 4),
        "F1 Test"      : round(f1_test, 4),
        "F1 Gap"       : round(f1_gap, 4),
        "Acc Train"    : round(acc_train, 4),
        "Acc Test"     : round(acc_test, 4),
        "Acc Gap"      : round(acc_gap, 4),
        "CV F1 Train"  : round(cv_f1_train, 4),
        "CV F1 Val"    : round(cv_f1_val, 4),
        "CV F1 Std"    : round(cv_f1_std, 4),
        "CV F1 Gap"    : round(cv_f1_gap, 4),
        "CV Acc Train" : round(cv_acc_train, 4),
        "CV Acc Val"   : round(cv_acc_val, 4),
        "CV Acc Gap"   : round(cv_acc_gap, 4),
        "Val-Test Diff": round(val_test_diff, 4),
        "Status"       : status,
        "Is_Overfit"   : is_overfit,
        "Diagnosis"    : diagnosis,
    }

    if verbose:
        icon = "✅" if status == "Good Fit" else ("⚠️" if status == "Overfitting Ringan" else "❌")
        print(
            f"  {icon} {name:24s} | {status:18s} | "
            f"F1 Tr/CV/Te: {f1_train:.4f}/{cv_f1_val:.4f}/{f1_test:.4f} | "
            f"F1 Gap: {f1_gap:+.4f} | CV Gap: {cv_f1_gap:+.4f} | Std: {cv_f1_std:.4f}"
        )

    return res


def validate_all_models_overfitting(
    all_results: Dict[str, dict],
    scenario_data_map: Dict[str, Tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, bool]],
    save_dir: Optional[str] = None,
    verbose: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Jalankan validasi overfitting multi-kriteria untuk SETIAP model dalam all_results.

    Parameters
    ----------
    all_results : dict
        Output hasil eksperimen {model_key: dict_metrik_dengan_model_obj}
    scenario_data_map : dict
        Peta {nama_skenario: (X_train, y_train, X_test, y_test, use_smote_cv)}
    save_dir : str, optional
        Jika diberikan, simpan overfitting_validation.csv dan overfitting_validation.json.
    """
    if verbose:
        print("\n" + "=" * 78)
        print("  VALIDASI OVERFITTING MULTI-KRITERIA (5-Fold CV + Hold-Out Gap)")
        print("=" * 78)

    records: List[Dict[str, Any]] = []
    for key, res in all_results.items():
        if not isinstance(res, dict) or "model_obj" not in res:
            continue
        scen = res.get("Skenario", "")
        if scen not in scenario_data_map:
            continue
        X_tr, y_tr, X_te, y_te, default_smote_cv = scenario_data_map[scen]
        model_smote_cv = bool(res.get("use_smote_cv", default_smote_cv))
        rec = validate_overfitting(
            name=key,
            model=res["model_obj"],
            X_train=X_tr,
            y_train=y_tr,
            X_test=X_te,
            y_test=y_te,
            scenario=scen,
            use_smote_cv=model_smote_cv,
            verbose=verbose,
        )
        records.append(rec)
        # Sinkronkan hasil validasi kembali ke dict all_results
        res["CV F1 Train"]     = rec["CV F1 Train"]
        res["CV F1 Val"]       = rec["CV F1 Val"]
        res["CV F1 Std"]       = rec["CV F1 Std"]
        res["CV F1 Gap"]       = rec["CV F1 Gap"]
        res["Overfit Status"]  = rec["Status"]
        res["Overfitting"]     = rec["Status"]
        res["Overfit Diag"]    = rec["Diagnosis"]

    df_val = pd.DataFrame(records)
    if not df_val.empty:
        df_val = df_val.sort_values(["F1 Test", "CV F1 Val"], ascending=False).reset_index(drop=True)

    status_counts = df_val["Status"].value_counts().to_dict() if not df_val.empty else {}
    report_dict = {
        "_meta": {
            "description": (
                "Validasi overfitting multi-kriteria untuk setiap model lintas 3 skenario "
                "menggunakan 5-Fold Stratified Cross-Validation (anti-leakage SMOTE di dalam fold) "
                "dan Hold-Out Train vs Test Gap pada F1-Score & Accuracy."
            ),
            "criteria": {
                "Good Fit"          : "F1 Gap <= 0.05, CV F1 Gap <= 0.05, Acc Gap <= 0.05, CV Acc Gap <= 0.05, CV F1 Std <= 0.05",
                "Overfitting Ringan": "Salah satu gap di rentang (0.05, 0.10] atau CV F1 Std > 0.05",
                "Overfitting Berat" : "Salah satu gap (F1/CV F1/Acc/CV Acc) > 0.10",
                "Underfitting"      : "F1 Train < 0.75 & CV F1 Val < 0.75 atau MCC <= 0.05",
            },
            "summary_counts": status_counts,
            "total_models"  : len(records),
        },
        "models": records,
    }

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        csv_path  = os.path.join(save_dir, "overfitting_validation.csv")
        json_path = os.path.join(save_dir, "overfitting_validation.json")
        df_val.to_csv(csv_path, index=False)
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(report_dict, f, indent=2, ensure_ascii=False, default=str)
        if verbose:
            print(f"\n  ✅ Laporan validasi overfitting CSV  : {csv_path}")
            print(f"  ✅ Laporan validasi overfitting JSON : {json_path}")

    if verbose and status_counts:
        print(f"  📊 Ringkasan Status Generalisasi ({len(records)} model): {status_counts}")

    return df_val, report_dict


def compute_learning_curve(
    model: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    use_smote_cv: bool = False,
    scoring: str = "f1",
    train_sizes: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Hitung Learning Curve (5-Fold Stratified CV) untuk mengecek konvergensi
    skor Train vs Validation seiring bertambahnya ukuran data latih.
    """
    if train_sizes is None:
        train_sizes = np.linspace(0.2, 1.0, 5)

    cv_est = _wrap_for_cv(model, use_smote_cv=use_smote_cv)
    sizes, train_scores, val_scores = learning_curve(
        cv_est,
        X_train,
        y_train,
        cv=CV,
        scoring=scoring,
        train_sizes=train_sizes,
        n_jobs=1,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    train_mean = np.mean(train_scores, axis=1)
    train_std  = np.std(train_scores, axis=1)
    val_mean   = np.mean(val_scores, axis=1)
    val_std    = np.std(val_scores, axis=1)
    final_gap  = float(train_mean[-1] - val_mean[-1])

    return {
        "train_sizes"      : [int(s) for s in sizes],
        "train_scores_mean": [round(float(v), 4) for v in train_mean],
        "train_scores_std" : [round(float(v), 4) for v in train_std],
        "val_scores_mean"  : [round(float(v), 4) for v in val_mean],
        "val_scores_std"   : [round(float(v), 4) for v in val_std],
        "final_gap"        : round(final_gap, 4),
    }
