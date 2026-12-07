"""
train.py
========
Script pelatihan model end-to-end sesuai Proposal Penelitian:
  Implementasi Feature Engineering dan Klasifikasi Machine Learning
  pada Sistem Prediksi Dini Penyakit Jantung

Alur 3 Skenario (Ablation & Comparative Study — Bab 5.1 Proposal):
  0. Deteksi lingkungan akselerasi GPU CUDA / fallback CPU
  1. Muat, audit, & deduplikasi pra-splitting (1.190 -> 918 baris unik)
  2. Skenario I  : Baseline 11 Fitur Asli + Preprocessing Anti-Leakage
                   (RF, XGBoost, SVM, KNN, GaussianNB, DecisionTree, Dummy)
  3. Skenario II : Clinical Feature Engineering (11 Asli + 6 Fitur Komposit)
  4. Skenario III: Full Pipeline Optimization
                   (FE + SMOTE k=5 + GridSearchCV 5-Fold scoring='f1' + Stacking Ensemble)
  5. Pilih model terbaik berdasarkan F1-Score & simpan artefak
     (models/best_heart_disease_model.joblib, scaler.joblib, pipeline_meta.json)
  6. Simpan laporan evaluasi multi-metrik (reports/)

Cara pakai:
    python src/train.py
    python src/train.py --data data/Heart_Disease.csv --metric F1-Score
    python src/train.py --no-tuning
"""

import argparse
import json
import os
import sys
import time

# Pastikan direktori src ada di path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_generator import CLEAN_CSV, audit, clean, deduplicate, load_raw, save_clean
from ml_core import (
    REPORTS_DIR,
    apply_smote,
    build_classification_reports_json,
    detect_gpu_environment,
    preprocess_split,
    save_pipeline_artifacts,
    select_best,
    summary_table,
    train_baseline,
    train_stacking,
    train_voting,
    tune_dt,
    tune_knn,
    tune_nb,
    tune_rf,
    tune_svm,
    tune_xgb,
    validate_all_models_overfitting,
)
from plotting import generate_report_figures


# ── Argumen CLI ────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="Latih & evaluasi 3 skenario model prediksi penyakit jantung sesuai proposal"
    )
    parser.add_argument(
        "--data",
        default=None,
        help="Path ke CSV mentah (default: data/Heart_Disease.csv)",
    )
    parser.add_argument(
        "--metric",
        default="Clinical Score",
        choices=["Clinical Score", "F1-Score", "F2-Score", "Recall", "MCC", "AUC-ROC", "PR-AUC", "Acc Test", "Bal Acc"],
        help="Metrik utama pemilihan model terbaik (default: Clinical Score — multi-aspek kesehatan)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.35,
        help="Decision threshold untuk inferensi klinis di predict.py (default: 0.35)",
    )
    parser.add_argument(
        "--no-tuning",
        action="store_true",
        help="Lewati Skenario III (hanya jalankan Skenario I & II)",
    )
    parser.add_argument(
        "--no-smote",
        action="store_true",
        help="Nonaktifkan SMOTE pada Skenario III (default: SMOTE aktif sesuai proposal)",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Kurangi output detail per model",
    )
    return parser.parse_args()


# ── Pipeline utama ─────────────────────────────────────────────────────────────

def main():
    args    = parse_args()
    verbose = not args.quiet
    t0      = time.time()

    print("\n" + "=" * 68)
    print("  TRAINING PIPELINE — Prediksi Dini Penyakit Jantung (Sesuai Proposal)")
    print("=" * 68)

    # 0) Deteksi akselerasi GPU CUDA & fallback CPU
    print("\n[ Step 0 ] Deteksi lingkungan komputasi (GPU CUDA / CPU fallback)...")
    env_info = detect_gpu_environment(verbose=True)

    # 1) Muat, audit, & deduplikasi pra-splitting (anti-data-leakage)
    print("\n[ Step 1 ] Akuisisi data, audit klinis, & deduplikasi pra-splitting...")
    if args.data and os.path.exists(args.data):
        df_raw = load_raw(args.data)
    else:
        df_raw = load_raw()

    audit_report = audit(df_raw, verbose=True)

    # Deduplikasi murni sebelum split (nilai 0 dipertahankan agar imputasi murni dari X_train)
    df_dedup = deduplicate(df_raw)

    # Simpan snapshot data bersih (Heart_Disease_clean.csv) untuk referensi & EDA
    df_clean_snapshot = clean(df_raw)
    save_clean(df_clean_snapshot, CLEAN_CSV)

    all_results = {}

    # 2) SKENARIO I — Baseline 11 Fitur Asli + Preprocessing Anti-Leakage
    print("\n" + "-" * 68)
    print("[ Step 2 ] SKENARIO I: Baseline 11 Fitur Asli + Preprocessing Anti-Leakage")
    print("-" * 68)
    X_tr_s1, X_te_s1, y_tr_s1, y_te_s1, scaler_s1, iqr_s1, med_s1 = preprocess_split(
        df_dedup, use_feature_engineering=False
    )
    res_s1 = train_baseline(
        X_tr_s1, X_te_s1, y_tr_s1, y_te_s1,
        env_info=env_info, scenario="Skenario I", verbose=verbose,
    )
    for k, v in res_s1.items():
        all_results[f"S1_{k}"] = v

    # 3) SKENARIO II — Clinical Feature Engineering (11 Asli + 6 Fitur Komposit)
    print("\n" + "-" * 68)
    print("[ Step 3 ] SKENARIO II: Clinical Feature Engineering (11 + 6 Fitur Kardiologi)")
    print("-" * 68)
    X_tr_s2, X_te_s2, y_tr_s2, y_te_s2, scaler_s2, iqr_s2, med_s2 = preprocess_split(
        df_dedup, use_feature_engineering=True
    )
    res_s2 = train_baseline(
        X_tr_s2, X_te_s2, y_tr_s2, y_te_s2,
        env_info=env_info, scenario="Skenario II", verbose=verbose,
    )
    for k, v in res_s2.items():
        all_results[f"S2_{k}"] = v

    # 4) SKENARIO III — Full Pipeline Anti-Overfitting:
    #    FE + ImbPipeline SMOTE intra-fold + Regularized GridSearchCV (5-Fold, f1) + Stacking & Soft Voting
    if not args.no_tuning:
        print("\n" + "-" * 68)
        print("[ Step 4 ] SKENARIO III: Anti-Overfitting Optimization (ImbPipeline SMOTE + Regularized Grid + Ensemble)")
        print("-" * 68)

        use_smote_opt = not args.no_smote
        if use_smote_opt:
            print("  ✅ Mode Anti-Leakage aktif: SMOTE (k=5) dibandingkan vs passthrough DI DALAM 5-Fold CV ImbPipeline")
            X_fit, y_fit = X_tr_s2, y_tr_s2
        else:
            X_fit, y_fit = X_tr_s2, y_tr_s2
            print("  ℹ️  SMOTE dinonaktifkan via --no-smote")

        print("\n  -- 1/8 Random Forest Tuning Anti-Overfitting (Model Utama 1) --")
        rf_best, all_results["S3_RF_Tuned"] = tune_rf(
            X_fit, y_fit, X_tr_s2, X_te_s2, y_tr_s2, y_te_s2,
            scoring="f1", scenario="Skenario III", verbose=verbose,
            use_smote_in_cv=use_smote_opt,
        )

        print("\n  -- 2/8 XGBoost Tuning Regularisasi L1/L2 (Model Utama 2) --")
        xgb_best, all_results["S3_XGBoost_Tuned"] = tune_xgb(
            X_fit, y_fit, X_tr_s2, X_te_s2, y_tr_s2, y_te_s2,
            env_info=env_info, scoring="f1", scenario="Skenario III", verbose=verbose,
            use_smote_in_cv=use_smote_opt,
        )

        print("\n  -- 3/8 SVM Tuning Anti-Overfitting (Model Utama 3) --")
        svm_best, all_results["S3_SVM_Tuned"] = tune_svm(
            X_fit, y_fit, X_tr_s2, X_te_s2, y_tr_s2, y_te_s2,
            scoring="f1", scenario="Skenario III", verbose=verbose,
            use_smote_in_cv=use_smote_opt,
        )

        print("\n  -- 4/8 KNN Tuning Anti-Overfitting (weights='uniform', k=7..17) --")
        knn_best, all_results["S3_KNN_Tuned"] = tune_knn(
            X_fit, y_fit, X_tr_s2, X_te_s2, y_tr_s2, y_te_s2,
            scoring="f1", scenario="Skenario III", verbose=verbose,
            use_smote_in_cv=use_smote_opt,
        )

        print("\n  -- 5/8 GaussianNB Tuning --")
        _, all_results["S3_GNB_Tuned"] = tune_nb(
            X_fit, y_fit, X_tr_s2, X_te_s2, y_tr_s2, y_te_s2,
            scoring="f1", scenario="Skenario III", verbose=verbose,
            use_smote_in_cv=use_smote_opt,
        )

        print("\n  -- 6/8 Decision Tree Tuning (Pre-Pruning + Cost-Complexity Pruning) --")
        _, all_results["S3_DT_Tuned"] = tune_dt(
            X_fit, y_fit, X_tr_s2, X_te_s2, y_tr_s2, y_te_s2,
            scoring="f1", scenario="Skenario III", verbose=verbose,
            use_smote_in_cv=use_smote_opt,
        )

        print("\n  -- 7/8 Stacking Ensemble Anti-Overfitting (RF + XGB + SVM + KNN -> LogReg C=0.5) --")
        _, all_results["S3_Stacking_Ensemble"] = train_stacking(
            rf_best, xgb_best, svm_best, knn_best,
            X_tr_s2, y_tr_s2, X_tr_s2, X_te_s2, y_tr_s2, y_te_s2,
            scenario="Skenario III", verbose=verbose, use_smote_cv=False,
        )

        print("\n  -- 8/8 Soft Voting Ensemble Anti-Overfitting (RF + XGB + SVM + KNN) --")
        _, all_results["S3_Soft_Voting"] = train_voting(
            rf_best, xgb_best, svm_best, knn_best,
            X_tr_s2, y_tr_s2, X_tr_s2, X_te_s2, y_tr_s2, y_te_s2,
            scenario="Skenario III", verbose=verbose, use_smote_cv=False,
        )

        # Tambahan komparator: KNN Tuned Anti-Overfitting pada 11 Fitur Asli (Skenario I Tuned)
        print("\n  -- Bonus Komparator: KNN Tuned Anti-Overfitting (11 Fitur Asli) --")
        _, all_results["S1_KNN_Tuned"] = tune_knn(
            X_tr_s1, y_tr_s1, X_tr_s1, X_te_s1, y_tr_s1, y_te_s1,
            scoring="f1", scenario="Skenario I", verbose=verbose,
            use_smote_in_cv=False,
        )

    # 4.5) Validasi Overfitting Multi-Kriteria untuk SETIAP model (5-Fold CV + Hold-Out Gap)
    print("\n" + "-" * 68)
    print("[ Step 4.5 ] Validasi Overfitting untuk Setiap Model (5-Fold CV + Hold-Out)")
    print("-" * 68)
    scenario_data_map = {
        "Skenario I"  : (X_tr_s1, y_tr_s1, X_te_s1, y_te_s1, False),
        "Skenario II" : (X_tr_s2, y_tr_s2, X_te_s2, y_te_s2, False),
        "Skenario III": (X_tr_s2, y_tr_s2, X_te_s2, y_te_s2, False),
    }
    df_overfit, _ = validate_all_models_overfitting(
        all_results,
        scenario_data_map=scenario_data_map,
        save_dir=REPORTS_DIR,
        verbose=True,
    )

    # 5) Pilih & simpan model terbaik (prioritas Good Fit!) + scaler + metadata pipeline
    print(f"\n[ Step 5 ] Memilih model terbaik berdasarkan '{args.metric}' (prioritas Good Fit)...")
    best_name, best_model, best_result = select_best(
        all_results, metric=args.metric, prefer_good_fit=True
    )

    uses_fe = best_result.get("Skenario") != "Skenario I"
    if uses_fe:
        chosen_scaler, chosen_iqr, chosen_med, chosen_cols = (
            scaler_s2, iqr_s2, med_s2, X_tr_s2.columns.tolist()
        )
    else:
        chosen_scaler, chosen_iqr, chosen_med, chosen_cols = (
            scaler_s1, iqr_s1, med_s1, X_tr_s1.columns.tolist()
        )

    save_pipeline_artifacts(
        best_name=best_name,
        best_model=best_model,
        best_result=best_result,
        scaler=chosen_scaler,
        iqr_bounds=chosen_iqr,
        train_medians=chosen_med,
        expected_cols=chosen_cols,
        use_feature_engineering=uses_fe,
        threshold=args.threshold,
        env_info=env_info,
    )

    # 6) Simpan laporan hasil eksperimen & audit
    print("\n[ Step 6 ] Menyimpan laporan eksperimen...")
    os.makedirs(REPORTS_DIR, exist_ok=True)

    df_summary = summary_table(all_results, sort_by=args.metric)
    summary_path = os.path.join(REPORTS_DIR, "all_experiment_results.csv")
    df_summary.to_csv(summary_path)
    print(f"  ✅ Tabel semua eksperimen disimpan ke: {summary_path}")

    cls_json = build_classification_reports_json(all_results, best_name, env_info=env_info)
    cls_path = os.path.join(REPORTS_DIR, "classification_reports.json")
    with open(cls_path, "w", encoding="utf-8") as f:
        json.dump(cls_json, f, indent=2, ensure_ascii=False, default=str)
    print(f"  ✅ Classification reports disimpan ke: {cls_path}")

    audit_path = os.path.join(REPORTS_DIR, "audit_dataset.json")
    with open(audit_path, "w", encoding="utf-8") as f:
        json.dump(audit_report, f, indent=2, ensure_ascii=False, default=str)
    print(f"  ✅ Audit dataset disimpan ke         : {audit_path}")

    # Figur laporan (300 DPI PNG di reports/figures/)
    generate_report_figures(
        all_results=all_results,
        df_overfit=df_overfit,
        scenario_data_map=scenario_data_map,
        best_name=best_name,
        y_test=y_te_s1,
        verbose=True,
    )

    # ── Ringkasan akhir ────────────────────────────────────────────────────────
    elapsed = time.time() - t0
    print(f"\n{'=' * 68}")
    print(f"  SELESAI dalam {elapsed:.1f} detik | Backend: {env_info['backend']}")
    print(f"  Model terbaik : {best_name} ({best_result.get('Skenario', '')})")
    print(f"  F1-Score      : {best_result['F1-Score']:.4f}  | F2-Score : {best_result['F2-Score']:.4f}")
    print(f"  Recall        : {best_result['Recall']:.4f}  | Precision: {best_result['Precision']:.4f}")
    print(f"  MCC           : {best_result['MCC']:.4f}  | Acc Test : {best_result['Acc Test']:.4f}")
    print(f"  ROC-AUC       : {best_result['AUC-ROC']:.4f}  | PR-AUC   : {best_result['PR-AUC']:.4f}")
    print(f"  CM            : TP={best_result['TP']} TN={best_result['TN']} "
          f"FP={best_result['FP']} FN={best_result['FN']}")
    print(f"{'=' * 68}\n")

    display_cols = [
        "Skenario", "Acc Test", "Recall", "Precision",
        "F1-Score", "F2-Score", "MCC", "AUC-ROC", "PR-AUC", "FN", "Overfitting",
    ]
    print("Ringkasan perbandingan seluruh skenario & algoritma:")
    print(df_summary[display_cols].to_string())


if __name__ == "__main__":
    main()
