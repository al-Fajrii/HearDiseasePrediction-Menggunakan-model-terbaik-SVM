# Data Dictionary — Heart_Disease.csv

Deskripsi singkat: dataset berisi rekam medis ringkas pasien dan indikator klinis untuk prediksi penyakit jantung (target). Kolom-kolom berikut adalah nama variabel seperti ada di file CSV.

- **age**: integer — Usia pasien dalam tahun.
- **sex**: binary (0,1) — Jenis kelamin (1 = laki-laki, 0 = perempuan).
- **chest pain type**: categorical (1–4) — Tipe nyeri dada; nilai numerik sesuai coding sumber dataset.
- **resting bp s**: integer — Tekanan darah sistolik saat istirahat (mm Hg). Nilai 0 dianggap implisit/missing pada dataset dan harus diubah menjadi NaN sebelum imputasi.
- **cholesterol**: integer — Kadar kolesterol total (mg/dL). Nilai 0 dianggap implisit/missing; ganti dengan NaN lalu imputasi.
- **fasting blood sugar**: binary (0,1) — Hasil gula darah puasa (1 = >120 mg/dL, 0 = ≤120).
- **resting ecg**: categorical (0–2) — Hasil elektrokardiogram saat istirahat (kode kategorik).
- **max heart rate**: integer — Denyut jantung maksimum yang tercatat (bpm).
- **exercise angina**: binary (0,1) — Ada angina saat olahraga (1 = ya, 0 = tidak).
- **oldpeak**: numeric — Depresi segmen ST (perubahan ST) pada latihan relative ke istirahat. Perhatikan desimal koma menggunakan koma dalam CSV (`,`) — pastikan parsing `decimal=','` jika diperlukan atau lakukan replace.
- **ST slope**: categorical (1–3) — Slope segmen ST saat latihan.
- **target**: binary (0,1) — Label target (1 = penyakit jantung terdeteksi / Sakit, 0 = tidak terdeteksi / Sehat).

## Fitur Komposit Hasil Clinical Feature Engineering (Bab 3.4 Proposal)

Dibentuk sebelum tahap One-Hot Encoding oleh `ClinicalHeartFeatureEngineer` (`src/ml_core.py`):

- **angina_cp_interaction**: float — `exercise angina × chest pain type`. Menangkap efek sinergis angina olahraga dan tipe nyeri dada (korelasi Pearson `r = +0.5120`).
- **st_ischemia_score**: float — `max(oldpeak, 0) × ST slope`. Mengukur keparahan iskemia subendokardial gabungan dari amplitudo depresi ST dan kemiringan lereng ST (`r = +0.4003`).
- **framingham_proxy_score**: float (0–5) — `I(age>=50) + I(resting bp s>=140) + I(cholesterol>=240) + I(fasting blood sugar==1) + I(sex==1)`. Indeks akumulasi faktor risiko klasik Framingham (`r = +0.3433`).
- **hr_reserve_ratio**: float — `max heart rate / max(220 - age, 100)`. Mengukur *Chronotropic Competence* atau persentase pencapaian detak jantung maksimum fisiologis sesuai usia (`r = -0.3353`).
- **rpp_index**: float — `(resting bp s × max heart rate) / 1000`. *Rate-Pressure Product (RPP)* sebagai proksi beban kerja hemodinamik & konsumsi oksigen miokardium (`r = -0.2711`).
- **chol_age_ratio**: float — `cholesterol / (age + 1)`. Menilai beban hiperkolesterolemia relatif terhadap usia biologis (`r = -0.1119`).

Catatan preprocessing dan penggunaan kolom:
- Nilai `0` pada kolom numerik klinis (mis. `resting bp s`, `cholesterol`, kadang `max heart rate`) tampaknya dipakai sebagai placeholder untuk missing; ganti dengan `NaN` lalu imputasi menggunakan median yang dihitung hanya dari data TRAIN (untuk mencegah data leakage).
- Kolom kategoris (`chest pain type`, `resting ecg`, `ST slope`) sebaiknya di-encode (One-Hot) setelah split; pastikan alignment kolom antara train dan test.
- `oldpeak` pada CSV menggunakan tanda koma sebagai desimal (`1,5`) — saat membaca CSV, set `decimal=','` atau lakukan normalisasi string ke format titik sebelum konversi numeric.
- Cek dan hapus/pertimbangkan duplikat jika ada — laporkan jumlah duplikat dalam audit.

Saran dokumentasi lisensi/atribusi dataset:
- Sumber dataset: (cantumkan sumber asli yang Anda gunakan, mis. Mendeley / UCI / publikasi terkait)
- Lisensi rekomendasi untuk laporan: "Dataset under CC BY 4.0 — attribution required" — simpan teks lengkap lisensi di `data/LICENSE` jika Anda mendistribusikan dataset bersama repositori.

Jika Anda ingin, saya bisa menghasilkan `data/LICENSE` dan menambahkan contoh kalimat atribusi di `README.md` atau notebook.
