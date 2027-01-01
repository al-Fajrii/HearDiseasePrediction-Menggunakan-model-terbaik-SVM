# Implementasi Feature Engineering dan Klasifikasi Machine Learning pada Sistem Prediksi Dini Penyakit Jantung

**Nama:** Muhammad Syafiq Al Fajri  
**NIM :** A11.2024.15698  
**Mata Kuliah:** Penambangan Data  
**Dosen Pengampu:** Junta Zeniarja, M.Kom  
**Universitas:** Universitas Dian Nuswantoro Semarang  
**Live Website (Vercel):** [https://cardiocdss.vercel.app](https://cardiocdss.vercel.app)  

---

## 📌 Deskripsi Proyek

Proyek ini membangun kerangka kerja Data Mining end-to-end untuk **prediksi dini penyakit jantung** (*Clinical Decision Support System / CDSS*) sesuai Proposal Penelitian, yang mengintegrasikan:

1. **Preprocessing Anti-Data-Leakage** (deduplikasi pra-split 1.190 → 918 baris unik, Stratified Train/Test Split 80:20, imputasi nilai `<= 0` dengan median `X_train`, IQR Winsorizing `X_train`, One-Hot Encoding `drop_first=True`, dan `StandardScaler` fit murni pada `X_train`).
2. **Clinical Feature Engineering Berbasis Domain Kardiologi** (`ClinicalHeartFeatureEngineer` berbasis `BaseEstimator` & `TransformerMixin`) dengan **6 fitur komposit baru**: `angina_cp_interaction`, `st_ischemia_score`, `framingham_proxy_score`, `hr_reserve_ratio`, `rpp_index`, dan `chol_age_ratio`.
3. **Penanganan Ketidakseimbangan Kelas Berlapis**: **SMOTE** (`k_neighbors=5`, hanya pada `X_train`: 734 → 812 sampel, 406:406) + **Cost-Sensitive Learning** (`class_weight='balanced'`, `scale_pos_weight`) + **Decision Threshold Tuning** (`0.35`).
4. **Komparasi Algoritma Utama & Ensemble**: **Random Forest**, **XGBoost** (dukungan GPU CUDA `tree_method="hist", device="cuda"` dengan fallback multi-core CPU / `HistGradientBoostingClassifier`), dan **SVM (RBF/Linear)**, bersama komparator **KNN**, **Gaussian Naive Bayes**, **Decision Tree (CART)**, **Dummy Baseline**, dan **Stacking Ensemble** (`RF + XGBoost + SVM + KNN → LogisticRegression`).
5. **Evaluasi Multi-Metrik Medis** dengan **F1-Score** sebagai metrik utama, dilengkapi **F2-Score**, **Recall**, **Precision**, **MCC**, **ROC-AUC**, **PR-AUC**, dan **Confusion Matrix**.

> ⚠️ **Disclaimer:** Prediksi yang dihasilkan bersifat pendukung keputusan (*second opinion*), **bukan** diagnosis medis final. Selalu konsultasikan hasil dengan dokter / tenaga medis profesional.

---

## 🗂️ Struktur Repositori

```
.
├── data/
│   ├── Heart_Disease.csv          # Dataset mentah (1.190 baris, sep=';', oldpeak desimal ',')
│   ├── Heart_Disease_clean.csv    # Snapshot dataset bersih (918 baris unik)
│   ├── data_dictionary.md         # Kamus 11 fitur asli + 6 fitur komposit kardiologi
│   └── source_dataset.md          # Informasi sumber dataset (Mendeley CC BY 4.0)
│
├── models/
│   ├── best_heart_disease_model.joblib   # Model terbaik terlatih (dipilih berdasarkan F1-Score)
│   ├── scaler.joblib                     # StandardScaler fit murni pada X_train
│   └── pipeline_meta.json                # Metadata preprocessing, FE, threshold, dan metrik model
│
├── notebooks/
│   └── uas_ml_heartdisease_knn_nb_svm_optimization.ipynb  # Notebook eksperimen lengkap (3 skenario)
│
├── reports/
│   ├── all_experiment_results.csv        # Tabel perbandingan 21 model lintas 3 skenario
│   ├── audit_dataset.json                # Laporan audit kualitas data
│   ├── classification_reports.json       # Classification report & multi-metrik tiap model
│   ├── overfitting_validation.csv        # Hasil validasi overfitting (5-Fold CV + Hold-Out) tiap model
│   ├── overfitting_validation.json       # Diagnosis overfitting & kriteria lengkap (JSON)
│   └── figures/                          # Visualisasi laporan resolusi tinggi (300 DPI PNG)
│       ├── 01_overfitting_train_cv_test.png
│       ├── 02_learning_curves.png
│       ├── 03_scenario_ablation_comparison.png
│       ├── 04_roc_pr_curves.png
│       └── 05_confusion_matrix_best_model.png
│
├── src/
│   ├── data_generator.py        # Akuisisi CSV, normalisasi oldpeak, audit, & deduplikasi
│   ├── ml_core.py               # Deteksi GPU/CPU, ClinicalHeartFeatureEngineer, 3 skenario & validasi overfitting
│   ├── plotting.py              # Pembangkit 5 figur evaluasi & learning curve (300 DPI PNG)
│   ├── train.py                 # Script pelatihan end-to-end 3 skenario + validasi overfitting + figur
│   ├── validate_overfitting.py  # Script khusus validasi overfitting 5-Fold CV + ekspor figur laporan
│   └── predict.py               # Shared inference pipeline (threshold tuning + 6 indikator kardiologi)
│
├── api/
│   └── main.py                  # Backend FastAPI opsional + dokumentasi Swagger (/docs)
│
├── web/                         # Aplikasi Web Modern CardioCDSS (Next.js 16 + React 19 + TypeScript)
│   ├── public/figures/          # 5 figur evaluasi resolusi tinggi (300 DPI PNG)
│   └── src/
│       ├── app/                 # Halaman Beranda (/), Cek Risiko, Data Medis, Akurasi AI, & API Serverless (/api/ml/*)
│       ├── components/          # HeroModelCard3D, RiskGauge, EkgMonitor, TopModelsComparison, TabPillGlide, dll.
│       ├── data/                # model_bundle.json (bobot eksak S1_SVM 76 KB + statistik & arena)
│       └── lib/                 # svmEngine.ts (inferensi SVM-RBF + Platt scaling + validasi input)
│
├── presentation/
│   └── script_video_uas.md      # Script video presentasi UAS sesuai rubrik Penambangan Data
│
├── requirements.txt             # Dependensi Python (training & FastAPI opsional)
└── README.md                    # Dokumentasi proyek
```

---

## 📊 Dataset & Clinical Feature Engineering

| Atribut         | Nilai                                                              |
|-----------------|--------------------------------------------------------------------|
| **Sumber**      | [Mendeley Data](https://data.mendeley.com/datasets/jtwbww4z9k/1)   |
| **Kontributor** | Sherko Murad                                                       |
| **DOI**         | `10.17632/jtwbww4z9k.1`                                            |
| **Lisensi**     | Creative Commons Attribution 4.0 (CC BY 4.0)                       |
| **Data Mentah** | 1.190 baris, 12 kolom (272 duplikat, 172 `cholesterol=0`, 1 `bp=0`)|
| **Data Unik**   | 918 baris (`508` positif [55,34%], `410` sehat [44,66%])           |
| **Split 80:20** | `X_train`: 734 sampel (406:328) · `X_test`: 184 sampel (102:82)    |

### 6 Fitur Komposit Kardiologi (Bab 3.4 Proposal)

| Fitur Rekayasa           | Formula                                                                      | Korelasi Pearson (`r`) |
|--------------------------|------------------------------------------------------------------------------|------------------------|
| `angina_cp_interaction`  | `exercise angina × chest pain type`                                          | **+0.5120**            |
| `st_ischemia_score`      | `max(oldpeak, 0) × ST slope`                                                 | **+0.4003**            |
| `framingham_proxy_score` | `I(age≥50) + I(bp≥140) + I(chol≥240) + I(fbs==1) + I(sex==1)`                | **+0.3433**            |
| `hr_reserve_ratio`       | `max heart rate / max(220 - age, 100)`                                       | **-0.3353**            |
| `rpp_index`              | `(resting bp s × max heart rate) / 1000`                                     | **-0.2711**            |
| `chol_age_ratio`         | `cholesterol / (age + 1)`                                                    | **-0.1119**            |

---

## 🔬 Arsitektur Pipeline & 3 Skenario Eksperimen

```
Heart_Disease.csv (1.190 baris)
    ↓ Normalisasi desimal oldpeak (',' → '.') & Audit Anomali Klinis
    ↓ Deduplikasi Pra-Splitting (272 baris dihapus → 918 baris unik)
    ↓ Stratified Train/Test Split 80:20 (random_state=42)
      ├── X_train: 734 sampel (406 Sakit, 328 Sehat)
      └── X_test : 184 sampel (102 Sakit,  82 Sehat — murni tanpa modifikasi sintetis)
    ↓ Preprocessing Anti-Data-Leakage (fit murni pada X_train)
      ├── Imputasi nilai <= 0 (cholesterol, resting bp s) → median X_train
      ├── IQR Winsorizing / Capping (Q1 - 1.5*IQR, Q3 + 1.5*IQR dari X_train)
      ├── [Skenario II & III] ClinicalHeartFeatureEngineer (+6 fitur komposit)
      ├── One-Hot Encoding (drop_first=True) + alignment kolom
      └── StandardScaler (fit murni pada X_train)
    ↓ 3 Skenario Eksperimen
      ├── Skenario I  : Baseline 11 Fitur Asli (RF, XGBoost, SVM, KNN, GNB, DT, Dummy)
      ├── Skenario II : Clinical Feature Engineering (11 + 6 Fitur Komposit)
      └── Skenario III: FE + SMOTE (k=5, 406:406) + GridSearchCV (5-Fold, scoring='f1')
                        + Stacking Ensemble (RF + XGBoost + SVM + KNN → LogisticRegression)
    ↓ Evaluasi Multi-Metrik: F1-Score (utama), F2-Score, Recall, Precision, MCC, ROC-AUC, PR-AUC
```

---

## 🏆 Ringkasan Hasil Eksperimen Terverifikasi (Test Set: 184 Sampel — Seleksi Multi-Aspek Klinis)

Untuk prediksi kesehatan (CDSS), model terbaik dipilih berdasarkan **Clinical Composite Score** (`0,25×F1 + 0,25×F2 + 0,20×CV_F1 + 0,15×PR-AUC + 0,15×ROC-AUC`) khusus dari kandidat yang lolos validasi **`Good Fit`** (bebas overfitting), sehingga menyeimbangkan keselamatan pasien (menekan *False Negative*), kualitas kalibrasi probabilitas, dan stabilitas 5-Fold CV.

| Peringkat | Model | Skenario | **Clinical Score** | Acc Test | Precision | Recall | F1-Score | F2-Score | MCC | ROC-AUC | PR-AUC | FN | Status Overfitting |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **1** | **SVM (RBF)** *(Best Klinis)* | **Skenario I** | **0.9126** | 0.8696 | 0.8250 | **0.9706** | 0.8919 | **0.9375** | 0.7456 | **0.9351** | **0.9407** | **3** | **Good Fit** |
| 2 | SVM (RBF + 6 FE) | Skenario II | 0.9065 | 0.8641 | 0.8291 | 0.9510 | 0.8858 | 0.9238 | 0.7304 | 0.9319 | 0.9288 | 5 | **Good Fit** |
| 3 | KNN Tuned (11 Fitur) | Skenario I | 0.9049 | 0.8696 | 0.8482 | 0.9314 | 0.8879 | 0.9135 | 0.7374 | 0.9341 | 0.9302 | 7 | **Good Fit** |
| 4 | **Soft Voting Ensemble** | Skenario III | 0.9019 | 0.8641 | 0.8348 | 0.9412 | 0.8848 | 0.9178 | 0.7284 | 0.9236 | 0.9277 | 6 | **Good Fit** |
| 5 | KNN Tuned (+6 FE) | Skenario III | 0.9013 | **0.8804** | **0.8636** | 0.9314 | **0.8962** | 0.9170 | **0.7587** | 0.9213 | 0.9130 | 7 | **Good Fit** |
| 6 | **Stacking Ensemble** | Skenario III | 0.8985 | 0.8533 | 0.8205 | 0.9412 | 0.8767 | 0.9143 | 0.7076 | 0.9182 | 0.9254 | 6 | **Good Fit** |
| 7 | SVM Tuned (SMOTE) | Skenario III | 0.8961 | 0.8533 | 0.8319 | 0.9216 | 0.8744 | 0.9021 | 0.7044 | 0.9230 | 0.9221 | 8 | **Good Fit** |
| 8 | XGBoost Tuned (L1/L2) | Skenario III | 0.8861 | 0.8261 | 0.8017 | 0.9118 | 0.8532 | 0.8874 | 0.6500 | 0.9011 | 0.9162 | 9 | Overfitting Ringan |
| 9 | GaussianNB Tuned | Skenario III | 0.8666 | 0.8370 | 0.8529 | 0.8529 | 0.8529 | 0.8529 | 0.6700 | 0.8999 | 0.8914 | 15 | **Good Fit** |
| 10 | Dummy Baseline | Skenario I | 0.6943 | 0.5543 | 0.5543 | 1.0000 | 0.7133 | 0.8615 | 0.0000 | 0.5000 | 0.5543 | 0 | Underfitting |

**Alasan Pemilihan `S1_SVM` (SVM Kernel RBF) untuk Prediksi Kesehatan (CDSS):**
- **Keselamatan Pasien Tertinggi**: Mencapai **Recall 97,06%** dan **F2-Score 93,75%** dengan hanya **3 False Negative** dari 102 pasien positif (vs 7 FN pada KNN Tuned).
- **Kalibrasi Probabilitas Halus & Akurat**: Meraih **ROC-AUC 93,51%** dan **PR-AUC 94,07%** tertinggi (kontinu via Platt Scaling, jauh lebih cocok untuk *threshold tuning* `0,35` dibandingkan KNN `k=9` yang probabilitasnya diskrit kelipatan `1/9`).
- **Terverifikasi `Good Fit` (Bebas Overfitting)**: `F1 Gap = +0,0176`, `CV F1 Gap = +0,0378`, serta termasuk dalam **3 Algoritma Klasifikasi Utama** pada Bab 4.1 Proposal.

---

## 🛡️ Validasi Overfitting Setiap Model (5-Fold Stratified CV + Hold-Out)

Dieksekusi otomatis di `src/train.py` maupun secara mandiri melalui `python src/validate_overfitting.py` (laporan lengkap pada `reports/overfitting_validation.csv` dan `reports/overfitting_validation.json`).

**Kriteria Diagnosis:**
- **Good Fit**: seluruh gap (`F1 Gap`, `CV F1 Gap`, `Acc Gap`, `CV Acc Gap`) `≤ 0.05` dan `CV F1 Std ≤ 0.05`
- **Overfitting Ringan**: salah satu gap di `(0.05, 0.10]` atau `CV F1 Std > 0.05`
- **Overfitting Berat**: salah satu gap `> 0.10`
- **Underfitting**: `F1 Train < 0.75 & CV F1 Val < 0.75` atau `MCC ≤ 0.05`

**Ringkasan (23 Model): `12 Good Fit` · `1 Overfitting Ringan` · `8 Overfitting Berat` · `2 Underfitting`**

| Model | Skenario | F1 Train | CV F1 Val (± Std) | F1 Test | F1 Gap | CV F1 Gap | Acc Gap | Status |
|---|---|---|---|---|---|---|---|---|
| `S3_KNN_Tuned` *(Best)* | Skenario III | 0.8747 | 0.8645 ± 0.0171 | **0.8962** | -0.0215 | +0.0131 | -0.0221 | **Good Fit** |
| `S1_SVM` | Skenario I | 0.9095 | 0.8695 ± 0.0271 | 0.8919 | +0.0176 | +0.0378 | +0.0283 | **Good Fit** |
| `S1_KNN_Tuned` | Skenario I | 0.8835 | 0.8743 ± 0.0248 | 0.8879 | -0.0044 | +0.0066 | -0.0004 | **Good Fit** |
| `S2_SVM` | Skenario II | 0.9052 | 0.8752 ± 0.0213 | 0.8858 | +0.0193 | +0.0284 | +0.0282 | **Good Fit** |
| `S3_Soft_Voting` | Skenario III | 0.8999 | 0.8679 ± 0.0242 | 0.8848 | +0.0151 | +0.0331 | +0.0228 | **Good Fit** |
| `S3_Stacking_Ensemble` | Skenario III | 0.9095 | 0.8712 ± 0.0222 | 0.8767 | +0.0328 | +0.0351 | +0.0446 | **Good Fit** |
| `S3_SVM_Tuned` | Skenario III | 0.8894 | 0.8762 ± 0.0184 | 0.8744 | +0.0150 | +0.0163 | +0.0228 | **Good Fit** |
| `S3_XGBoost_Tuned` | Skenario III | 0.9055 | **0.8764** ± 0.0189 | 0.8532 | +0.0523 | +0.0325 | +0.0690 | Overfitting Ringan |
| `S1_DecisionTree` | Skenario I | 1.0000 | 0.8116 ± 0.0482 | 0.7511 | +0.2489 | +0.1884 | +0.2989 | Overfitting Berat |
| `S1_Dummy Baseline` | Skenario I | 0.7123 | 0.7123 ± 0.0023 | 0.7133 | -0.0010 | +0.0000 | -0.0012 | Underfitting |

---

## 🚀 Cara Menjalankan

### 1. Install dependensi
```bash
pip install -r requirements.txt
```

### 2. Latih ulang seluruh 3 skenario + validasi overfitting & generate artefak
```bash
python src/train.py
```

### 3. Jalankan validasi overfitting saja (cepat, tanpa mengulang GridSearchCV)
```bash
python src/validate_overfitting.py
```
Opsi CLI tambahan:
- `--metric F1-Score` (default: `F1-Score`; pilihan lain: `F2-Score`, `Recall`, `MCC`, `AUC-ROC`, `PR-AUC`, `Acc Test`)
- `--threshold 0.35` (decision threshold klinis default di `predict.py`)
- `--no-tuning` (hanya jalankan Skenario I & II)
- `--no-smote` (uji Skenario III tanpa SMOTE)

### 4. Jalankan Website Modern CardioCDSS (Next.js + Serverless SVM)
```bash
cd web
npm install
npm run dev
```
Buka di browser: **http://localhost:3000** *(atau langsung akses versi produksi daring di **[https://cardiocdss.vercel.app](https://cardiocdss.vercel.app)**).*

### 5. (Opsional) Jalankan Dokumentasi API Swagger Lokal (FastAPI)
```bash
uvicorn api.main:app --reload --reload-dir api --reload-dir src --host 127.0.0.1 --port 8000
```
Buka Swagger UI di **http://127.0.0.1:8000/docs**.

---

© 2026 Muhammad Syafiq Al Fajri (`A11.2024.15698`) | Universitas Dian Nuswantoro Semarang
