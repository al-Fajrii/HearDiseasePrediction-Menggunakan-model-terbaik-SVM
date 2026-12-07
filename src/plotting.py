"""
plotting.py
===========
Modul pembangkit visualisasi evaluasi & validasi overfitting berstandar laporan ilmiah
(300 DPI, PNG) ke direktori `reports/figures/`.

Figur yang dihasilkan:
  1. 01_overfitting_train_cv_test.png   — F1 Train vs 5-Fold CV Val vs F1 Test (21 model)
  2. 02_learning_curves.png             — Learning Curve 5-Fold CV (F1-Score) model utama & terbaik
  3. 03_scenario_ablation_comparison.png— Perbandingan Ablation Skenario I vs II vs III
  4. 04_roc_pr_curves.png               — Kurva ROC & Precision-Recall model utama & terbaik
  5. 05_confusion_matrix_best_model.png — Confusion Matrix & ringkasan metrik model terbaik
"""

import os
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")  # Backend non-interaktif agar aman di CLI / server
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay

from ml_core import REPORTS_DIR, compute_learning_curve

FIGURES_DIR = os.path.join(REPORTS_DIR, "figures")


def plot_overfitting_comparison(
    df_overfit: pd.DataFrame,
    out_path: str,
) -> str:
    """Plot bar chart F1 Train vs 5-Fold CV Val vs F1 Test untuk seluruh model."""
    plot_df = df_overfit.sort_values("F1 Test", ascending=True).reset_index(drop=True)
    y_pos = np.arange(len(plot_df))
    h = 0.26

    fig, ax = plt.subplots(figsize=(13, max(7.5, len(plot_df) * 0.44)))
    ax.barh(y_pos + h, plot_df["F1 Train"],  h, label="F1 Train",           color="#4C78A8", alpha=0.88)
    ax.barh(y_pos,     plot_df["CV F1 Val"], h, label="5-Fold CV Val F1",   color="#F58518", alpha=0.92)
    ax.barh(y_pos - h, plot_df["F1 Test"],   h, label="F1 Test (Hold-Out)", color="#54A24B", alpha=0.92)

    labels = [
        f"{row['Model']}  [{row['Status']}]"
        for _, row in plot_df.iterrows()
    ]
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9)

    # Anotasi gap F1 di sisi kanan batang
    for i, row in plot_df.iterrows():
        x_max = max(row["F1 Train"], row["CV F1 Val"], row["F1 Test"])
        gap_txt = f"gap={row['F1 Gap']:+.3f} | cv={row['CV F1 Gap']:+.3f}"
        color = "#1B7837" if row["Status"] == "Good Fit" else ("#B2182B" if "Berat" in row["Status"] else "#555555")
        ax.text(min(x_max + 0.008, 1.005), i, gap_txt, va="center", fontsize=8, color=color, fontweight="medium")

    ax.set_xlabel("F1-Score", fontsize=11, fontweight="bold")
    ax.set_xlim(0.55, 1.24)
    ax.set_title(
        "Validasi Overfitting Seluruh Model: F1 Train vs 5-Fold CV Val vs F1 Test",
        fontsize=13, fontweight="bold", pad=12,
    )
    ax.legend(loc="lower right", frameon=True, fontsize=9.5)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_learning_curves(
    all_results: Dict[str, dict],
    scenario_data_map: Dict[str, Tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, bool]],
    best_name: str,
    out_path: str,
    model_keys: Optional[List[str]] = None,
) -> str:
    """
    Plot Learning Curve (5-Fold Stratified CV) khusus untuk Best Model secara default
    (2 panel berdampingan: F1-Score & Recall medis) agar fokus, jelas, dan cepat.
    Jika `model_keys` diberikan (>1 model), akan menampilkan grid per model.
    """
    if model_keys is None or len(model_keys) == 1:
        target_key = best_name if model_keys is None else model_keys[0]
        res = all_results[target_key]
        scen = res["Skenario"]
        X_tr, y_tr, _, _, default_smote_cv = scenario_data_map[scen]
        use_smote_cv = bool(res.get("use_smote_cv", default_smote_cv))

        lc_f1  = compute_learning_curve(res["model_obj"], X_tr, y_tr, use_smote_cv=use_smote_cv, scoring="f1")
        lc_rec = compute_learning_curve(res["model_obj"], X_tr, y_tr, use_smote_cv=use_smote_cv, scoring="recall")

        fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
        panels = [
            (axes[0], lc_f1,  "F1-Score (Metrik Keseimbangan)", "F1-Score"),
            (axes[1], lc_rec, "Recall / Sensitivitas Medis",    "Recall"),
        ]
        status = res.get("Overfit Status", res.get("Overfitting", "Good Fit"))
        title_color = "#1B7837" if status == "Good Fit" else "#B2182B"

        for ax, lc, sub_title, ylabel in panels:
            sizes = np.array(lc["train_sizes"])
            tr_m, tr_s = np.array(lc["train_scores_mean"]), np.array(lc["train_scores_std"])
            va_m, va_s = np.array(lc["val_scores_mean"]),   np.array(lc["val_scores_std"])

            ax.plot(sizes, tr_m, "o-", color="#4C78A8", linewidth=2.2, markersize=6, label=f"Train {ylabel}")
            ax.fill_between(sizes, tr_m - tr_s, tr_m + tr_s, alpha=0.16, color="#4C78A8")
            ax.plot(sizes, va_m, "s-", color="#0E8A5F", linewidth=2.2, markersize=6, label=f"5-Fold CV Val {ylabel}")
            ax.fill_between(sizes, va_m - va_s, va_m + va_s, alpha=0.16, color="#0E8A5F")

            # Anotasi nilai akhir di titik sampel maksimum
            ax.annotate(
                f"{tr_m[-1]:.4f}", (sizes[-1], tr_m[-1]),
                textcoords="offset points", xytext=(-8, 8), ha="right",
                fontsize=8.5, fontweight="bold", color="#2B5B84",
            )
            ax.annotate(
                f"{va_m[-1]:.4f}", (sizes[-1], va_m[-1]),
                textcoords="offset points", xytext=(-8, -14), ha="right",
                fontsize=8.5, fontweight="bold", color="#0A6C4A",
            )

            ax.set_title(
                f"{sub_title} (Final CV Gap: {lc['final_gap']:+.4f})",
                fontsize=11, fontweight="bold",
            )
            ax.set_xlabel("Jumlah Sampel Latih", fontsize=10)
            ax.set_ylabel(ylabel, fontsize=10)
            ax.set_ylim(0.75, 1.02)
            ax.grid(True, linestyle="--", alpha=0.35)
            ax.legend(loc="lower right", fontsize=9, frameon=True)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

        fig.suptitle(
            f"Learning Curve Model Terbaik: {target_key} ({scen}) — Status: {status}",
            fontsize=13.5, fontweight="bold", color=title_color, y=1.02,
        )
        plt.tight_layout()
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        return out_path

    # Mode multi-model opsional jika model_keys berisi >1 model
    n_cols = 2
    n_rows = int(np.ceil(len(model_keys) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 3.9 * n_rows))
    axes = np.array(axes).reshape(-1)

    for idx, key in enumerate(model_keys):
        res = all_results[key]
        scen = res["Skenario"]
        X_tr, y_tr, _, _, default_smote_cv = scenario_data_map[scen]
        use_smote_cv = bool(res.get("use_smote_cv", default_smote_cv))
        lc = compute_learning_curve(
            res["model_obj"], X_tr, y_tr, use_smote_cv=use_smote_cv, scoring="f1"
        )

        ax = axes[idx]
        sizes = np.array(lc["train_sizes"])
        tr_m, tr_s = np.array(lc["train_scores_mean"]), np.array(lc["train_scores_std"])
        va_m, va_s = np.array(lc["val_scores_mean"]), np.array(lc["val_scores_std"])

        ax.plot(sizes, tr_m, "o-", color="#4C78A8", linewidth=2, label="Train F1")
        ax.fill_between(sizes, tr_m - tr_s, tr_m + tr_s, alpha=0.16, color="#4C78A8")
        ax.plot(sizes, va_m, "s-", color="#E45756", linewidth=2, label="5-Fold CV Val F1")
        ax.fill_between(sizes, va_m - va_s, va_m + va_s, alpha=0.16, color="#E45756")

        status = res.get("Overfit Status", res.get("Overfitting", ""))
        title_color = "#1B7837" if status == "Good Fit" else "#B2182B"
        ax.set_title(
            f"{key} — {status} (Final CV Gap: {lc['final_gap']:+.4f})",
            fontsize=10.5, fontweight="bold", color=title_color,
        )
        ax.set_xlabel("Jumlah Sampel Latih", fontsize=9.5)
        ax.set_ylabel("F1-Score", fontsize=9.5)
        ax.set_ylim(0.65, 1.03)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="lower right", fontsize=8.5, frameon=True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    for j in range(len(model_keys), len(axes)):
        axes[j].axis("off")

    fig.suptitle(
        "Learning Curves (5-Fold Stratified CV, F1-Score) — Diagnosis Overfitting per Model",
        fontsize=14, fontweight="bold", y=1.01,
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_scenario_ablation(
    all_results: Dict[str, dict],
    out_path: str,
) -> str:
    """Plot perbandingan Ablation Study Skenario I vs II vs III per algoritma."""
    algos = [
        ("SVM",           "S1_SVM",           "S2_SVM",           "S3_SVM_Tuned"),
        ("Random Forest", "S1_Random Forest", "S2_Random Forest", "S3_RF_Tuned"),
        ("XGBoost",       "S1_XGBoost",       "S2_XGBoost",       "S3_XGBoost_Tuned"),
        ("KNN",           "S1_KNN",           "S2_KNN",           "S3_KNN_Tuned"),
        ("GaussianNB",    "S1_GaussianNB",    "S2_GaussianNB",    "S3_GNB_Tuned"),
        ("DecisionTree",  "S1_DecisionTree",  "S2_DecisionTree",  "S3_DT_Tuned"),
    ]
    metrics = [("F1-Score", "F1-Score (Metrik Utama)"), ("Recall", "Recall (Sensitivitas)"), ("AUC-ROC", "ROC-AUC")]

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))
    x = np.arange(len(algos))
    w = 0.25

    for ax, (m_key, m_title) in zip(axes, metrics):
        s1_vals = [all_results[k1][m_key] if k1 in all_results else 0.0 for _, k1, _, _ in algos]
        s2_vals = [all_results[k2][m_key] if k2 in all_results else 0.0 for _, _, k2, _ in algos]
        s3_vals = [all_results[k3][m_key] if k3 in all_results else 0.0 for _, _, _, k3 in algos]

        b1 = ax.bar(x - w, s1_vals, w, label="Skenario I (11 Fitur)", color="#4C78A8")
        b2 = ax.bar(x,     s2_vals, w, label="Skenario II (+6 FE)",   color="#F58518")
        b3 = ax.bar(x + w, s3_vals, w, label="Skenario III (+SMOTE+Grid)", color="#54A24B")

        for bars in (b1, b2, b3):
            for bar in bars:
                val = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2, val + 0.008,
                    f"{val:.2f}", ha="center", va="bottom", fontsize=7.5, rotation=90,
                )

        if "S3_Stacking_Ensemble" in all_results:
            st_val = all_results["S3_Stacking_Ensemble"][m_key]
            ax.axhline(st_val, color="#E45756", linestyle="--", linewidth=1.4,
                       label=f"Stacking S3 ({st_val:.4f})")

        ax.set_xticks(x)
        ax.set_xticklabels([a[0] for a in algos], rotation=20, ha="right", fontsize=9)
        ax.set_ylim(0.55, 1.08)
        ax.set_title(m_title, fontsize=11.5, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(loc="lower right", fontsize=8, frameon=True)

    fig.suptitle(
        "Ablation & Comparative Study: Skenario I vs Skenario II vs Skenario III (Test Set, n=184)",
        fontsize=13.5, fontweight="bold", y=1.02,
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_roc_pr_curves(
    all_results: Dict[str, dict],
    y_test: pd.Series,
    best_name: str,
    out_path: str,
) -> str:
    """Plot kurva ROC dan Precision-Recall berdampingan untuk model utama & terbaik."""
    keys = list(dict.fromkeys([
        k for k in [
            best_name,
            "S2_SVM",
            "S3_SVM_Tuned",
            "S3_RF_Tuned",
            "S3_XGBoost_Tuned",
            "S3_KNN_Tuned",
            "S3_Stacking_Ensemble",
        ]
        if k in all_results and all_results[k].get("y_prob") is not None
    ]))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8))

    for k in keys:
        y_prob = all_results[k]["y_prob"]
        RocCurveDisplay.from_predictions(
            y_test, y_prob, name=k, ax=axes[0],
        )
        PrecisionRecallDisplay.from_predictions(
            y_test, y_prob, name=k, ax=axes[1],
        )

    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.4, label="Random (AUC = 0.50)")
    axes[0].set_title("ROC Curve — Model Terbaik & Utama", fontsize=12, fontweight="bold")
    axes[0].grid(True, linestyle="--", alpha=0.35)
    axes[0].legend(loc="lower right", fontsize=8.5)

    axes[1].set_title("Precision-Recall Curve — Model Terbaik & Utama", fontsize=12, fontweight="bold")
    axes[1].grid(True, linestyle="--", alpha=0.35)
    axes[1].legend(loc="lower left", fontsize=8.5)

    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_confusion_matrix_best(
    best_name: str,
    best_result: dict,
    y_test: pd.Series,
    out_path: str,
) -> str:
    """Plot Confusion Matrix + panel metrik klinis lengkap untuk model terbaik."""
    fig, (ax_cm, ax_txt) = plt.subplots(
        1, 2, figsize=(10.5, 4.6), gridspec_kw={"width_ratios": [1.25, 1]}
    )

    ConfusionMatrixDisplay.from_predictions(
        y_test,
        best_result["y_pred"],
        display_labels=["Sehat (0)", "Sakit (1)"],
        cmap="Blues",
        ax=ax_cm,
        colorbar=False,
    )
    ax_cm.set_title(f"Confusion Matrix — {best_name}", fontsize=12, fontweight="bold")

    ax_txt.axis("off")
    metrics_text = (
        f"Model Terbaik : {best_name}\n"
        f"Skenario      : {best_result.get('Skenario', '')}\n"
        f"Status Overfit: {best_result.get('Overfit Status', best_result.get('Overfitting', ''))}\n"
        f"{'-'*34}\n"
        f"F1-Score (Utama): {best_result['F1-Score']:.4f}\n"
        f"F2-Score        : {best_result['F2-Score']:.4f}\n"
        f"Recall          : {best_result['Recall']:.4f}\n"
        f"Precision       : {best_result['Precision']:.4f}\n"
        f"Accuracy (Test) : {best_result['Acc Test']:.4f}\n"
        f"Balanced Acc    : {best_result['Bal Acc']:.4f}\n"
        f"MCC             : {best_result['MCC']:.4f}\n"
        f"ROC-AUC         : {best_result['AUC-ROC']:.4f}\n"
        f"PR-AUC          : {best_result['PR-AUC']:.4f}\n"
        f"{'-'*34}\n"
        f"TP = {best_result['TP']}   | TN = {best_result['TN']}\n"
        f"FP = {best_result['FP']}   | FN = {best_result['FN']} (pasien sakit lolos)"
    )
    ax_txt.text(
        0.04, 0.5, metrics_text,
        va="center", ha="left", family="monospace", fontsize=10,
        bbox=dict(boxstyle="round,pad=0.6", facecolor="#F4F6F9", edgecolor="#CBD5E1"),
    )

    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_report_figures(
    all_results: Dict[str, dict],
    df_overfit: pd.DataFrame,
    scenario_data_map: Dict[str, Tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, bool]],
    best_name: str,
    y_test: pd.Series,
    figures_dir: str = FIGURES_DIR,
    verbose: bool = True,
) -> Dict[str, str]:
    """Hasilkan seluruh 5 figur laporan (300 DPI) ke `reports/figures/`."""
    os.makedirs(figures_dir, exist_ok=True)
    saved: Dict[str, str] = {}

    if verbose:
        print(f"\n[ Menyimpan figur laporan ke: {figures_dir} ]")

    saved["overfitting_comparison"] = plot_overfitting_comparison(
        df_overfit, os.path.join(figures_dir, "01_overfitting_train_cv_test.png")
    )
    if verbose:
        print(f"  ✅ 01_overfitting_train_cv_test.png")

    saved["learning_curves"] = plot_learning_curves(
        all_results, scenario_data_map, best_name,
        os.path.join(figures_dir, "02_learning_curves.png"),
    )
    if verbose:
        print(f"  ✅ 02_learning_curves.png")

    saved["scenario_ablation"] = plot_scenario_ablation(
        all_results, os.path.join(figures_dir, "03_scenario_ablation_comparison.png")
    )
    if verbose:
        print(f"  ✅ 03_scenario_ablation_comparison.png")

    saved["roc_pr_curves"] = plot_roc_pr_curves(
        all_results, y_test, best_name,
        os.path.join(figures_dir, "04_roc_pr_curves.png"),
    )
    if verbose:
        print(f"  ✅ 04_roc_pr_curves.png")

    saved["confusion_matrix"] = plot_confusion_matrix_best(
        best_name, all_results[best_name], y_test,
        os.path.join(figures_dir, "05_confusion_matrix_best_model.png"),
    )
    if verbose:
        print(f"  ✅ 05_confusion_matrix_best_model.png")

    return saved
