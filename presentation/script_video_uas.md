# Script Video Presentasi UAS Penambangan Data — CardioCDSS

**Judul Proyek:** CardioCDSS — Sistem Pendukung Keputusan Klinis Evaluasi Risiko Dini Penyakit Jantung Koroner  
**Penyusun:** Muhammad Syafiq Al Fajri (A11.2024.15698 · Kelompok 4401)  
**Durasi Target:** ± 7–10 menit (terstruktur mengikuti 7 kriteria rubrik UAS Penambangan Data target **Level 4 / Sangat Baik**)  
**Persiapan Sebelum Rekam:**
1. Jalankan `.\start-dev.ps1` sehingga **Next.js (`http://localhost:3000`)** dan **FastAPI (`http://127.0.0.1:8000`)** aktif.
2. Siapkan 3 tab browser:
   - Tab 1: `http://localhost:3000` (CardioCDSS Web App)
   - Tab 2: `http://127.0.0.1:8000/docs` (Swagger API Documentation FastAPI)
   - Tab 3: VS Code membuka `src/ml_core.py`, `src/predict.py`, dan `api/main.py`

---

## 0. Pembukaan (00:00 – 00:35)
> **[Visual]:** Buka halaman **Beranda (`http://localhost:3000`)** di layar penuh. Tunjukkan Hero Section dan kartu performa model aktif.

**Narasi:**
> "Assalamualaikum warahmatullahi wabarakatuh. Perkenalkan, saya Muhammad Syafiq Al Fajri dengan NIM A11.2024.15698.  
> Pada kesempatan UAS Penambangan Data ini, saya mempresentasikan proyek **CardioCDSS** — sebuah *Clinical Decision Support System* berbasis Machine Learning yang telah saya bangun dengan arsitektur web modern **Next.js** dan **FastAPI** untuk evaluasi risiko dini penyakit jantung koroner.  
> Presentasi ini akan saya sampaikan berurutan mengikuti seluruh kriteria penilaian: mulai dari pemahaman masalah dan data, praproses anti kebocoran, pemodelan dan perbandingan, evaluasi serta ambang keputusan, penjelasan dan keadilan model, hingga demo aplikasi dan arsitektur."

---

## 1. Pemahaman Masalah dan Data — Bobot 10% (00:35 – 01:45)
> **[Visual]:** Tetap di **Beranda (`/`)**, sorot peringatan IGD di bagian bawah, lalu klik tab **Data Medis (`/data-medis`)**. Tunjukkan 4 kartu KPI (918 data, 508 sakit, 410 sehat) dan grafik proporsi.

**Narasi:**
> "**Pertama, pemahaman masalah, pengguna, dan data.**  
> Pengguna utama sistem ini ada dua: pertama **pasien** sebagai pendamping persiapan konsultasi dokter, dan kedua **tenaga medis** sebagai alat bantu *second opinion* skrining awal.  
> Keputusan yang didukung adalah klasifikasi risiko penyakit jantung koroner — apakah pasien masuk kategori *Risiko Rendah* atau *Perlu Pemeriksaan Konfirmasi Dokter* seperti EKG Treadmill dan Ekokardiografi.  
>
> Dalam domain medis, **akibat kesalahan klasifikasi bersifat asimetris**: kesalahan **False Negative** — yaitu pasien yang sebenarnya sakit jantung tetapi diprediksi sehat — berakibat sangat fatal karena pasien bisa pulang tanpa penanganan lanjutan. Sebaliknya, **False Positive** hanya berdampak pada pemeriksaan konfirmasi tambahan. Karena itu, tujuan utama proyek ini adalah meminimalkan False Negative dengan memprioritaskan **Recall** dan **Clinical Score**.  
>
> Untuk datanya, kami menggunakan dataset *Heart Disease* dari Mendeley Data (lisensi CC BY 4.0) yang awalnya terdiri dari 1.190 baris. Setelah audit data, ditemukan **272 baris duplikat** sehingga tersisa **918 rekam medis unik** — terdiri dari **508 pasien sakit (55,3%)** dan **410 pasien sehat (44,7%)**.  
> Kami juga secara eksplisit mengakui **keterbatasan data**: terdapat nilai anomali `<= 0` pada kolesterol (172 data) dan tekanan darah (1 data), ukuran sampel menengah, serta data berasal dari kohort klinis internasional. Oleh karena itu, CardioCDSS ditegaskan sebagai *second opinion*, bukan pengganti diagnosis dokter."

---

## 2. Praproses Tanpa Kebocoran (Anti-Data-Leakage) — Bobot 15% (01:45 – 03:00)
> **[Visual]:** Pindah ke VS Code, tampilkan `src/ml_core.py` (fungsi `preprocess_split` & `_run_grid_search`) dan `models/pipeline_meta.json`.

**Narasi:**
> "**Kedua, praproses tanpa kebocoran data atau anti-data-leakage.**  
> Di file `src/ml_core.py` pada fungsi `preprocess_split`, langkah pertama yang dilakukan adalah **Stratified Train-Test Split 80:20** (`random_state=42`, 734 data latih dan 184 data uji) **sebelum transformasi statistik apa pun dilakukan**.  
>
> Setelah data dipisah, seluruh parameter statistik dihitung **murni hanya dari `X_train`**:
> 1. Nilai tidak wajar `<= 0` pada `cholesterol` dan `resting bp s` diimputasi menggunakan **median `X_train`** (kolesterol `238.0` dan tekanan darah `130.0`).
> 2. *Outlier* ditangani dengan **IQR Winsorizing** menggunakan batas `Q1 - 1.5*IQR` dan `Q3 + 1.5*IQR` dari `X_train`.
> 3. **StandardScaler** di-`fit` murni pada `X_train`, lalu disimpan ke `models/scaler.joblib` untuk proses `.transform()` saja pada `X_test` dan saat inferensi aplikasi.
> 4. Untuk penanganan ketidakseimbangan kelas, **SMOTE (`k_neighbors=5`)** dibungkus langsung **di dalam `imblearn.pipeline.Pipeline`** saat 5-Fold Cross Validation — sehingga sampel sintetis tidak pernah bocor ke fold validasi maupun data uji.  
>
> Buktinya bisa dilihat pada `models/pipeline_meta.json` yang menyimpan seluruh parameter murni dari `X_train`, dan pada hasil validasi di mana model terpilih memiliki *F1 Gap* sangat kecil, hanya **+0,0176**."

---

## 3. Pemodelan dan Perbandingan — Bobot 15% (03:00 – 04:30)
> **[Visual]:** Kembali ke browser, klik tab **Akurasi AI (`/akurasi`)**. Sorot bagian **Perbandingan Top 4 Model Terbaik** (coba klik toggle *"4 Algoritma Terbaik"* dan *"Top 4 Skor Klinis"*), lalu tunjukkan grafik batang komparasi dan tab **23 Model** serta **Kurva 300 DPI (Validasi Overfitting)**.

**Narasi:**
> "**Ketiga, pemodelan dan perbandingan.**  
> Kami menguji total **23 konfigurasi model** lintas 3 skenario eksperimen — termasuk **Dummy Baseline** (akurasi 55,4%, ROC-AUC 50,0%) sebagai acuan minimum — mencakup algoritma **SVM-RBF, KNN, Random Forest, XGBoost, Gaussian Naive Bayes, Decision Tree, Soft Voting Ensemble, dan Stacking Ensemble**.  
>
> Di halaman **Akurasi AI** ini, kita dapat membandingkan **Top 4 algoritma terbaik yang lulus uji Good Fit** menggunakan **Stratified 5-Fold Cross Validation**:
> 1. **S1_SVM (SVM Kernel RBF — Model Aktif):** Akurasi Test **87,0%**, Recall **97,1%**, F1-Score **89,2%**, ROC-AUC **93,5%**, dengan **CV F1 Val 86,95% ± 2,71%** (*simpangan baku 0,0271*), dan hanya **3 kasus False Negative**.
> 2. **S1_KNN_Tuned (KNN Manhattan k=13):** Akurasi **87,0%**, Recall **93,1%**, F1 **88,8%**, ROC-AUC **93,4%**, CV F1 **87,43% ± 2,48%**, 7 FN.
> 3. **S3_Soft_Voting (Ensemble RF+XGB+SVM+KNN):** Akurasi **86,4%**, Recall **94,1%**, F1 **88,5%**, ROC-AUC **92,4%**, CV F1 **86,79% ± 2,42%**, 6 FN.
> 4. **S1_GaussianNB:** Akurasi **85,9%**, Recall **91,2%**, F1 **87,7%**, ROC-AUC **89,6%**, CV F1 **85,36% ± 2,28%**, 9 FN.  
>
> **Mengapa kami memilih `S1_SVM` dan tidak memilih Random Forest atau XGBoost?**  
> Jika kita lihat pada tabel 23 model dan kurva **Validasi Overfitting**, Random Forest dan XGBoost mencatat *F1 Train* hingga **1,00**, tetapi jatuh di data uji (*F1 Gap* > 0,13 — **Overfitting Berat**). Sebaliknya, `S1_SVM` terbukti **Good Fit**, stabil lintas 5 fold, memiliki **Clinical Score tertinggi (91,3%)**, dan jumlah pasien sakit terlewat paling sedikit (**hanya 3 dari 102 pasien**)."

---

## 4. Evaluasi dan Ambang Keputusan — Bobot 15% (04:30 – 05:35)
> **[Visual]:** Tetap di **Akurasi AI (`/akurasi`)** menyorot **Confusion Matrix (184 Pasien Uji)** dan tab **Kurva ROC & PR**, lalu pindah sebentar ke **Cek Risiko (`/cek-risiko`)** dan buka akordion *"Pengaturan Sensitivitas Skrining"*.

**Narasi:**
> "**Keempat, evaluasi metrik dan pemilihan ambang keputusan (threshold).**  
> Selain akurasi, kami mengevaluasi **F1-Macro (86,38%)**, **F1-Score (89,19%)**, **F2-Score (93,75%)**, **MCC (0,7456)**, **ROC-AUC (93,51%)**, dan **PR-AUC (94,07%)**.  
> Pada Confusion Matrix 184 pasien uji (`TP=99, TN=61, FP=21, FN=3`), **Recall per kelas** adalah **97,1% untuk kelas Sakit (99/102)** dan **74,4% untuk kelas Sehat (61/82)**.  
>
> Ambang keputusan dipilih pada **0,35** (bukan default 0,50) berdasarkan **biaya nyata medis**: melewatkan pasien sakit jantung jauh lebih berbahaya dibanding menyarankan cek EKG lanjutan. Di halaman **Cek Risiko**, dokter juga tetap diberi kendali sensitivitas ambang antara `0,25` hingga `0,65`.  
> Untuk **pelaporan ketidakpastian**, sistem tidak hanya menampilkan keputusan biner ya/tidak, melainkan **probabilitas risiko kontinu (0–100%)** pada Risk Gauge, serta melaporkan simpangan baku 5-Fold CV (`±2,71%`) pada laporan validasi."

---

## 5. Penjelasan (Explainability) dan Keadilan — Bobot 10% (05:35 – 06:50)
> **[Visual]:** Di **Data Medis (`/data-medis`)**, tunjukkan grafik *Keluhan Nyeri Dada* (sorot batang merah tinggi pada *Tanpa Nyeri Khas*) dan *Eksplorer Distribusi*. Lalu pindah ke **Cek Risiko (`/cek-risiko`)**, klik preset **"Mudah Sesak Tanpa Nyeri"**, tunjukkan **Grafik Faktor Risiko Dua Arah**, **Ringkasan Kondisi**, **Poin Diskusi Dokter**, lalu klik sub-tab **Simulasi Perbaikan** dan geser slider tensi/kolesterol!

**Narasi:**
> "**Kelima, penjelasan global, penjelasan lokal, serta audit kelompok dan tindak lanjut.**  
> Secara **global**, pada halaman **Data Medis**, kita dapat melihat distribusi 918 rekam medis — termasuk perbandingan median pasien sehat vs sakit untuk detak jantung maksimum, tekanan darah, kolesterol, usia, dan penurunan segmen ST (*oldpeak*).  
>
> Dari audit kelompok pada grafik keluhan dada, kami menemukan pola krusial: kelompok pasien **Asymptomatic (tanpa nyeri dada khas)** justru memiliki jumlah kasus sakit jantung tertinggi, dan distribusi risiko juga berbeda antara kelompok **laki-laki dan perempuan**. Sebagai **tindak lanjut**, kami merancang:
> 1. Peringatan khusus *silent ischemia* dan poin pertanyaan konsultasi dokter bagi pasien tanpa nyeri dada tajam.
> 2. **Penjelasan lokal per pasien** di halaman **Cek Risiko** berupa **Grafik Faktor Risiko Dua Arah** (*counterfactual impact*) yang menunjukkan persis faktor mana yang menaikkan risiko (merah) dan faktor mana yang menjaga tetap sehat (hijau).
> 3. **Simulasi Perbaikan (*What-If*)** agar pasien dapat melihat tindak lanjut nyata: misalnya jika tekanan darah dan kolesterol diturunkan ke target normal, estimasi risiko turun drastis, dan pasien dapat mengunduh **Ringkasan Pemeriksaan HTML** untuk dibawa ke dokter."

---

## 6. Aplikasi dan Arsitektur — Bobot 20% (06:50 – 08:15)
> **[Visual]:**
> 1. Tunjukkan mode **Surat Lab & EKG Dokter** di `/cek-risiko` (geser slider `Oldpeak` agar gelombang EKG bergerak real-time).
> 2. Tunjukkan tampilan responsif mobile (tekan `F12` → Toggle Device Toolbar → tunjukkan Bottom Navigation Bar & Live Risk Banner).
> 3. Pindah ke Tab 2: **`http://127.0.0.1:8000/docs`** (Swagger UI FastAPI) → klik `GET /api/health` → *Try it out* → *Execute*!
> 4. Tunjukkan sekilas `api/main.py` (schema `PatientInput` Pydantic) dan footer Tech Stack di website.

**Narasi:**
> "**Keenam, aplikasi dan arsitektur sistem.**  
> Proyek ini telah ditingkatkan dari prototipe Streamlit menjadi arsitektur web modern yang terpisah (*decoupled*):
> - **Frontend (`web/`):** Dibangun dengan **Next.js 16 (App Router), React 19, TypeScript, Tailwind CSS v4, Framer Motion, dan Recharts**, yang responsif baik di desktop maupun mobile (dengan *bottom navigation bar* dan *live risk banner*).
> - **Backend ML API (`api/main.py`):** Dibangun dengan **FastAPI + Uvicorn** yang memanggil langsung pipeline `src/predict.py` dan dihubungkan ke Next.js melalui reverse proxy `/api/ml/*`.
> - **API Terdokumentasi:** Seperti terlihat di `http://127.0.0.1:8000/docs`, seluruh endpoint (`/api/health`, `/api/predict`, `/api/simulate`, `/api/dataset-stats`, `/api/model-arena`, `/api/batch-predict`) terdokumentasi otomatis melalui OpenAPI / Swagger UI.
> - **Validasi Masukan:** Setiap request divalidasi ketat menggunakan **Pydantic `BaseModel`** (misalnya usia 20–90, tekanan darah 0–220, kolesterol 0–620, serta validasi kelengkapan 11 kolom CSV pada fitur uji massal).
> - **Pemantauan:** Tersedia endpoint `GET /api/health` untuk memantau status layanan, model aktif, ambang keputusan, dan integritas dataset, serta mekanisme *error handling* dan *auto-retry* di antarmuka pengguna."

---

## 7. Penutup (08:15 – 08:40)
> **[Visual]:** Kembali ke halaman **Beranda (`/`)** atau **Cek Risiko (`/cek-risiko`)** sambil memperlihatkan footer Tech Stack.

**Narasi:**
> "Demikian presentasi proyek **CardioCDSS**. Dengan pipeline anti-data-leakage, validasi 23 model lintas 5-Fold CV, pemilihan model `S1_SVM` yang bebas overfitting dengan Recall 97,1%, penjelasan lokal & simulasi perbaikan, serta arsitektur Next.js dan FastAPI yang terdokumentasi, sistem ini siap digunakan sebagai pendamping skrining dini penyakit jantung.  
> Terima kasih atas perhatiannya, wassalamualaikum warahmatullahi wabarakatuh."

---

## Bonus: Cheat Sheet Tanya Jawab Lisan Dosen (Bobot 15%)

| Pertanyaan yang Sering Muncul | Jawaban Singkat & Tepat (Berbasis Kode Proyek) |
| :--- | :--- |
| **1. Bagaimana kamu yakin tidak ada data leakage?** | Di `src/ml_core.py` (`preprocess_split`), `train_test_split` dilakukan **paling awal**. Median imputasi (`cholesterol=238`, `bp=130`), batas IQR Winsorizing, dan `StandardScaler` di-`fit` hanya pada `X_train` lalu disimpan ke `models/pipeline_meta.json` & `models/scaler.joblib`. SMOTE juga dibungkus di dalam `imblearn.pipeline.Pipeline` saat GridSearchCV sehingga tidak bocor ke fold validasi. |
| **2. Kenapa tidak pakai XGBoost atau Random Forest padahal populer?** | Hasil validasi di `reports/overfitting_validation.csv` membuktikan RF & XGBoost mengalami **Overfitting Berat** (`F1 Train = 1.00`, `F1 Gap > 0.13`) pada dataset berukuran 918 baris. Sebaliknya, `S1_SVM` (Kernel RBF) lulus **Good Fit** (`F1 Gap = +0.0176`), stabil di 5-Fold CV (`±2,71%`), dan punya **False Negative terendah (3 pasien)**. |
| **3. Kenapa threshold 0,35 bukan 0,50?** | Karena biaya kesalahan medis tidak simetris: False Negative (pasien sakit lolos) jauh lebih berisiko nyawa dibanding False Positive (cek lanjutan). Menurunkan threshold ke `0.35` meningkatkan Recall kelas Sakit hingga `97,1%`. |
| **4. Bagaimana penjelasan lokal di web dihitung?** | Di `api/main.py` (`compute_local_feature_impacts`), sistem menjalankan analisis *counterfactual*: mengganti satu per satu dari 11 fitur pasien ke profil referensi sehat (`HEALTHY_REFERENCE`) lalu mengukur selisih probabilitas (`base_prob - alt_prob`) dalam persen. |
| **5. Mengapa memisahkan Next.js dan FastAPI?** | Agar *UI/UX* modern, responsif, dan cepat (Next.js + Recharts + Framer Motion) terpisah bersih dari *runtime* Python ML (`scikit-learn`/`joblib`), memiliki dokumentasi OpenAPI (`/docs`), validasi input Pydantic, dan mudah di-deploy terpisah (mis. Vercel untuk frontend & Render/Railway untuk FastAPI). |
