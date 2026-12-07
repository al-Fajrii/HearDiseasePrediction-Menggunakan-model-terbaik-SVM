"""
validate_overfitting.py
=======================
Script validasi overfitting multi-kriteria untuk SETIAP model lintas 3 skenario
(Skenario I, Skenario II, dan Skenario III) tanpa perlu mengulang GridSearchCV penuh.

Kriteria validasi per model:
  1. Hold-Out Train vs Test Gap (F1-Score & Accuracy)
  2. Stratified 5-Fold Cross-Validation (Train vs Validation) anti-data-leakage
     — untuk Skenario III, SMOTE (k=5) dibungkus dalam imblearn Pipeline sehingga
       sintesis hanya terjadi pada fold latih, bukan fold validasi
  3. Stabilitas varians antar-fold (CV F1 Val Std)
  4. Konsistensi Validasi vs Test (|CV F1 Val - F1 Test|)
  5. Klasifikasi otomatis: Good Fit | Overfitting Ringan | Overfitting Berat | Underfitting

Luaran:
  - reports/overfitting_validation.csv
  - reports/overfitting_validation.json

Cara pakai:
    python src/validate_overfitting.py
"""

import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from data_generator import deduplicate, load_raw
from ml_core import (
    CV,
    RANDOM_STATE,
    REPORTS_DIR,
    apply_smote,
    build_xgb_estimator,
    detect_gpu_environment,
    evaluate,
    preprocess_split,
    select_best,
    train_baseline,
    validate_all_models_overfitting,
)
from plotting import generate_report_figures


def _load_best_params() -> dict:
    """Muat best_params Skenario III dari reports/classification_reports.json jika tersedia."""
    cls_path = os.path.join(REPORTS_DIR, "classification_reports.json")
    if not os.path.exists(cls_path):
        return {}
    with open(cls_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return {
        k: v.get("best_params", {})
        for k, v in data.items()
        if isinstance(v, dict) and "best_params" in v
    }


def main():
    t0 = time.time()
    print("\n" + "=" * 78)
    print("  VALIDASI OVERFITTING — Evaluasi Generalisasi Seluruh Model (3 Skenario)")
    print("=" * 78)

    env_info = detect_gpu_environment(verbose=True)
    df_raw   = load_raw()
    df_dedup = deduplicate(df_raw)

    # Preprocessing Skenario I (11 fitur asli) & Skenario II/III (11 + 6 fitur komposit)
    X_tr_s1, X_te_s1, y_tr_s1, y_te_s1, _, _, _ = preprocess_split(
        df_dedup, use_feature_engineering=False
    )
    X_tr_s2, X_te_s2, y_tr_s2, y_te_s2, _, _, _ = preprocess_split(
        df_dedup, use_feature_engineering=True
    )
    X_smote, y_smote = apply_smote(X_tr_s2, y_tr_s2, k_neighbors=5)

    all_results = {}

    # Skenario I (7 model)
    res_s1 = train_baseline(
        X_tr_s1, X_te_s1, y_tr_s1, y_te_s1,
        env_info=env_info, scenario="Skenario I", verbose=False,
    )
    for k, v in res_s1.items():
        all_results[f"S1_{k}"] = v

    # Skenario II (7 model)
    res_s2 = train_baseline(
        X_tr_s2, X_te_s2, y_tr_s2, y_te_s2,
        env_info=env_info, scenario="Skenario II", verbose=False,
    )
    for k, v in res_s2.items():
        all_results[f"S2_{k}"] = v

    # Skenario III (model tuned + Stacking + Soft Voting menggunakan best_params terverifikasi)
    saved_params = _load_best_params()

    def _split_smote(params: dict, defaults: dict):
        merged = dict(defaults)
        merged.update(params or {})
        use_sm = bool(merged.pop("smote", False))
        return merged, use_sm

    rf_params,  rf_sm  = _split_smote(saved_params.get("S3_RF_Tuned"), {
        "n_estimators": 200, "max_depth": 5, "min_samples_leaf": 4, "max_features": "sqrt", "class_weight": None,
    })
    xgb_params, xgb_sm = _split_smote(saved_params.get("S3_XGBoost_Tuned"), {
        "n_estimators": 120, "max_depth": 3, "learning_rate": 0.03,
        "subsample": 0.8, "colsample_bytree": 0.75, "min_child_weight": 3, "reg_alpha": 1.0, "reg_lambda": 3.0,
    })
    svm_params, svm_sm = _split_smote(saved_params.get("S3_SVM_Tuned"), {
        "C": 1.0, "kernel": "rbf", "gamma": "scale", "class_weight": None,
    })
    knn_params, knn_sm = _split_smote(saved_params.get("S3_KNN_Tuned"), {
        "n_neighbors": 9, "weights": "uniform", "metric": "manhattan",
    })
    gnb_params, gnb_sm = _split_smote(saved_params.get("S3_GNB_Tuned"), {"var_smoothing": 1e-9})
    dt_params,  dt_sm  = _split_smote(saved_params.get("S3_DT_Tuned"), {
        "criterion": "gini", "max_depth": 4, "min_samples_leaf": 8, "ccp_alpha": 0.0,
    })

    rf_best  = RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=1, **rf_params)
    xgb_best = build_xgb_estimator(env_info, n_jobs=1, **xgb_params)
    svm_best = SVC(probability=True, random_state=RANDOM_STATE, **svm_params)
    knn_best = KNeighborsClassifier(**knn_params)
    gnb_best = GaussianNB(**gnb_params)
    dt_best  = DecisionTreeClassifier(random_state=RANDOM_STATE, **dt_params)

    s3_models = {
        "S3_RF_Tuned"     : (rf_best,  rf_sm),
        "S3_XGBoost_Tuned": (xgb_best, xgb_sm),
        "S3_SVM_Tuned"    : (svm_best, svm_sm),
        "S3_KNN_Tuned"    : (knn_best, knn_sm),
        "S3_GNB_Tuned"    : (gnb_best, gnb_sm),
        "S3_DT_Tuned"     : (dt_best,  dt_sm),
    }
    print("\n[ Melatih model Skenario III (FE + Regularized Anti-Overfitting) untuk validasi ]")
    for key, (est, use_sm) in s3_models.items():
        fit_X, fit_y = (X_smote, y_smote) if use_sm else (X_tr_s2, y_tr_s2)
        all_results[key] = evaluate(
            key, est, X_tr_s2, X_te_s2, y_tr_s2, y_te_s2,
            X_fit=fit_X, y_fit=fit_y,
            verbose=False, scenario="Skenario III",
        )
        all_results[key]["use_smote_cv"] = use_sm

    from sklearn.ensemble import VotingClassifier

    stacking = StackingClassifier(
        estimators=[
            ("rf",  clone(rf_best)),
            ("xgb", clone(xgb_best)),
            ("svm", clone(svm_best)),
            ("knn", clone(knn_best)),
        ],
        final_estimator=LogisticRegression(C=0.5, max_iter=1000, random_state=RANDOM_STATE),
        cv=CV,
        stack_method="predict_proba",
        n_jobs=1,
    )
    all_results["S3_Stacking_Ensemble"] = evaluate(
        "S3_Stacking_Ensemble", stacking, X_tr_s2, X_te_s2, y_tr_s2, y_te_s2,
        verbose=False, scenario="Skenario III",
    )
    all_results["S3_Stacking_Ensemble"]["use_smote_cv"] = False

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
    all_results["S3_Soft_Voting"] = evaluate(
        "S3_Soft_Voting", voting, X_tr_s2, X_te_s2, y_tr_s2, y_te_s2,
        verbose=False, scenario="Skenario III",
    )
    all_results["S3_Soft_Voting"]["use_smote_cv"] = False

    s1_knn_params, _ = _split_smote(saved_params.get("S1_KNN_Tuned"), {
        "n_neighbors": 15, "weights": "uniform", "metric": "manhattan",
    })
    all_results["S1_KNN_Tuned"] = evaluate(
        "S1_KNN_Tuned", KNeighborsClassifier(**s1_knn_params),
        X_tr_s1, X_te_s1, y_tr_s1, y_te_s1,
        verbose=False, scenario="Skenario I",
    )
    all_results["S1_KNN_Tuned"]["use_smote_cv"] = False

    # Validasi overfitting untuk seluruh model
    scenario_data_map = {
        "Skenario I"  : (X_tr_s1, y_tr_s1, X_te_s1, y_te_s1, False),
        "Skenario II" : (X_tr_s2, y_tr_s2, X_te_s2, y_te_s2, False),
        "Skenario III": (X_tr_s2, y_tr_s2, X_te_s2, y_te_s2, False),
    }
    df_val, _ = validate_all_models_overfitting(
        all_results,
        scenario_data_map=scenario_data_map,
        save_dir=REPORTS_DIR,
        verbose=True,
    )

    best_name, _, _ = select_best(all_results, metric="Clinical Score", prefer_good_fit=True)
    generate_report_figures(
        all_results=all_results,
        df_overfit=df_val,
        scenario_data_map=scenario_data_map,
        best_name=best_name,
        y_test=y_te_s1,
        verbose=True,
    )

    cols = [
        "Model", "Skenario", "F1 Train", "CV F1 Val", "F1 Test",
        "F1 Gap", "CV F1 Gap", "CV F1 Std", "Acc Gap", "Status",
    ]
    print("\nTabel Lengkap Validasi Overfitting (Semua Model):")
    print(df_val[cols].to_string(index=False))
    print(f"\nSelesai dalam {time.time() - t0:.1f} detik.")


if __name__ == "__main__":
    main()
