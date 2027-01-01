import bundleJson from "@/data/model_bundle.json";
import type {
  BatchRow,
  FeatureImpact,
  PatientFinding,
  PatientInput,
  PredictionResponse,
  RadarPoint,
  SimulationResponse,
} from "@/lib/clinical";
import { ECG_LABELS, SLOPE_LABELS } from "@/lib/clinical";

type ModelBundle = typeof bundleJson;
const BUNDLE = bundleJson as ModelBundle;

const FEATURE_LABELS_PATIENT: Record<string, string> = {
  age: "Usia",
  sex: "Jenis Kelamin",
  "chest pain type": "Keluhan Dada",
  "resting bp s": "Tekanan Darah",
  cholesterol: "Kolesterol Total",
  "fasting blood sugar": "Gula Darah Puasa",
  "resting ecg": "Rekam Jantung (EKG)",
  "max heart rate": "Detak Jantung Maks",
  "exercise angina": "Nyeri Saat Aktivitas",
  oldpeak: "Penurunan Segmen ST",
  "ST slope": "Arah Segmen ST",
};

interface RawPatient {
  age: number;
  sex: number;
  "chest pain type": number;
  "resting bp s": number;
  cholesterol: number;
  "fasting blood sugar": number;
  "resting ecg": number;
  "max heart rate": number;
  "exercise angina": number;
  oldpeak: number;
  "ST slope": number;
}

const HEALTHY_REFERENCE: RawPatient = {
  age: 45.0,
  sex: 0,
  "chest pain type": 2,
  "resting bp s": 118.0,
  cholesterol: 188.0,
  "fasting blood sugar": 0,
  "resting ecg": 0,
  "max heart rate": 165.0,
  "exercise angina": 0,
  oldpeak: 0.0,
  "ST slope": 1,
};

function clip(val: number, lo: number, hi: number): number {
  return Math.min(hi, Math.max(lo, val));
}

function assertRange(name: string, val: number, min: number, max: number): number {
  if (!Number.isFinite(val) || val < min || val > max) {
    throw new Error(`Input '${name}' tidak valid (${val}). Rentang yang diizinkan: ${min}–${max}.`);
  }
  return val;
}

export function toRawPatient(p: Partial<PatientInput>): RawPatient {
  if (!p || typeof p !== "object") {
    throw new Error("Payload input pasien tidak valid.");
  }
  const age = assertRange("age", Number(p.age ?? 49), 20, 90);
  const sex = Math.round(assertRange("sex", Number(p.sex ?? 0), 0, 1));
  const cp = Math.round(assertRange("chest_pain_type", Number(p.chest_pain_type ?? 3), 1, 4));
  const bp = assertRange("resting_bp_s", Number(p.resting_bp_s ?? 160), 0, 220);
  const chol = assertRange("cholesterol", Number(p.cholesterol ?? 242), 0, 620);
  const fbs = Math.round(assertRange("fasting_blood_sugar", Number(p.fasting_blood_sugar ?? 0), 0, 1));
  const ecg = Math.round(assertRange("resting_ecg", Number(p.resting_ecg ?? 0), 0, 2));
  const hr = assertRange("max_heart_rate", Number(p.max_heart_rate ?? 152), 60, 210);
  const angina = Math.round(assertRange("exercise_angina", Number(p.exercise_angina ?? 0), 0, 1));
  const oldpeak = assertRange("oldpeak", Number(p.oldpeak ?? 1.0), -3.0, 6.5);
  const slope = Math.round(assertRange("st_slope", Number(p.st_slope ?? 2), 1, 3));

  if (p.threshold !== undefined && p.threshold !== null) {
    assertRange("threshold", Number(p.threshold), 0.2, 0.75);
  }

  return {
    age,
    sex,
    "chest pain type": cp,
    "resting bp s": bp,
    cholesterol: chol,
    "fasting blood sugar": fbs,
    "resting ecg": ecg,
    "max heart rate": hr,
    "exercise angina": angina,
    oldpeak,
    "ST slope": slope,
  };
}

function computeEngineeredFeatures(raw: RawPatient): Record<string, number> {
  const anginaCp = raw["exercise angina"] * raw["chest pain type"];
  const stIschemia = Math.max(raw.oldpeak, 0) * raw["ST slope"];
  const framingham =
    (raw.age >= 50 ? 1 : 0) +
    (raw["resting bp s"] >= 140 ? 1 : 0) +
    (raw.cholesterol >= 240 ? 1 : 0) +
    (raw["fasting blood sugar"] === 1 ? 1 : 0) +
    (raw.sex === 1 ? 1 : 0);
  const hrReserve = raw["max heart rate"] / Math.max(220.0 - raw.age, 100.0);
  const rpp = (raw["resting bp s"] * raw["max heart rate"]) / 1000.0;
  const cholAge = raw.cholesterol / (raw.age + 1.0);

  return {
    angina_cp_interaction: Number(anginaCp.toFixed(4)),
    st_ischemia_score: Number(stIschemia.toFixed(4)),
    framingham_proxy_score: Number(framingham.toFixed(4)),
    hr_reserve_ratio: Number(hrReserve.toFixed(4)),
    rpp_index: Number(rpp.toFixed(4)),
    chol_age_ratio: Number(cholAge.toFixed(4)),
  };
}

/**
 * Exact scikit-learn S1_SVM (RBF kernel + Platt sigmoid probability) inference.
 * Matches src/predict.py bit-for-bit (< 1e-6 tolerance).
 */
export function runSvmPredictRaw(rawInput: RawPatient, threshold?: number) {
  const { meta, svm } = BUNDLE;

  // Step 1: Impute <= 0 values using X_train median
  const cleaned: RawPatient = { ...rawInput };
  if (cleaned.cholesterol <= 0) cleaned.cholesterol = meta.train_median.cholesterol;
  if (cleaned["resting bp s"] <= 0) cleaned["resting bp s"] = meta.train_median["resting bp s"];

  // Step 2: IQR Winsorizing using X_train bounds
  const bounds = meta.iqr_bounds as Record<string, number[]>;
  cleaned.age = clip(cleaned.age, bounds.age[0], bounds.age[1]);
  cleaned["resting bp s"] = clip(
    cleaned["resting bp s"],
    bounds["resting bp s"][0],
    bounds["resting bp s"][1]
  );
  cleaned.cholesterol = clip(
    cleaned.cholesterol,
    bounds.cholesterol[0],
    bounds.cholesterol[1]
  );
  cleaned["max heart rate"] = clip(
    cleaned["max heart rate"],
    bounds["max heart rate"][0],
    bounds["max heart rate"][1]
  );
  cleaned.oldpeak = clip(cleaned.oldpeak, bounds.oldpeak[0], bounds.oldpeak[1]);

  // Step 3: Engineered features (computed on imputed+clipped data, same as src/predict.py)
  const engineered = computeEngineeredFeatures(cleaned);

  // Step 4 & 5: One-Hot Encoding + StandardScaler aligned to meta.expected_cols
  // scale_cols order: ["age", "resting bp s", "cholesterol", "max heart rate", "oldpeak"]
  const scaleMap: Record<string, number> = {};
  meta.scale_cols.forEach((col, i) => {
    const val = cleaned[col as keyof RawPatient];
    scaleMap[col] = (val - meta.scaler_mean[i]) / meta.scaler_std[i];
  });

  const x: number[] = meta.expected_cols.map((col) => {
    if (col in scaleMap) return scaleMap[col];
    const sepIdx = col.lastIndexOf("_");
    const baseCol = col.slice(0, sepIdx) as keyof RawPatient;
    const targetVal = Number(col.slice(sepIdx + 1));
    return Math.round(cleaned[baseCol]) === targetVal ? 1.0 : 0.0;
  });

  // Step 6: RBF Kernel decision function f(x) = sum_i dual_coef[i] * exp(-gamma * ||sv_i - x||^2) + intercept
  // Note: libsvm binary SVC with classes=[0,1] stores decision value for class 0 vs 1;
  // scikit-learn's predict_proba uses sigmoid_predict(dec_value, probA, probB) where
  // dec_value = -f(x) when classes=[0,1] (libsvm's first seen class determines sign).
  // Verified directly against joblib model: f(x) = sum(dual_coef * K) + intercept,
  // and libsvm sigmoid_predict(f(x), probA, probB) gives P(y=1).
  let decision = svm.intercept;
  const nSv = svm.support_vectors.length;
  const nFeat = x.length;
  const gamma = svm.gamma;

  for (let i = 0; i < nSv; i++) {
    const sv = svm.support_vectors[i];
    let sqDist = 0;
    for (let j = 0; j < nFeat; j++) {
      const diff = sv[j] - x[j];
      sqDist += diff * diff;
    }
    decision += svm.dual_coef[i] * Math.exp(-gamma * sqDist);
  }

  // LibSVM Platt scaling for binary SVC (classes=[0, 1]):
  // P(y=0) = sigmoid_predict(-decision, probA, probB), P(y=1) = 1 - P(y=0)
  const fApB = -decision * svm.probA + svm.probB;
  const probSehat =
    fApB >= 0
      ? Math.exp(-fApB) / (1.0 + Math.exp(-fApB))
      : 1.0 / (1.0 + Math.exp(fApB));
  const probSakit = 1.0 - probSehat;

  const activeThreshold =
    threshold !== undefined && !Number.isNaN(threshold)
      ? Number(threshold)
      : Number(meta.decision_threshold ?? 0.35);

  const label = probSakit >= activeThreshold ? 1 : 0;

  return {
    label,
    prob_sehat: probSehat,
    prob_sakit: probSakit,
    threshold: activeThreshold,
    engineered_features: engineered,
    model_name: meta.best_model,
  };
}

function formatPatientValue(col: string, raw: RawPatient): string {
  const v = raw[col as keyof RawPatient];
  if (col === "age") return `${Math.round(v)} tahun`;
  if (col === "sex") return Math.round(v) === 1 ? "Laki-laki" : "Perempuan";
  if (col === "chest pain type") {
    return (
      {
        1: "Nyeri menekan saat beban",
        2: "Nyeri ringan tidak khas",
        3: "Nyeri non-jantung",
        4: "Tanpa nyeri dada khas",
      }[Math.round(v)] ?? String(v)
    );
  }
  if (col === "resting bp s") return v <= 0 ? "Estimasi 130 mmHg" : `${Math.round(v)} mmHg`;
  if (col === "cholesterol") return v <= 0 ? "Estimasi 238 mg/dL" : `${Math.round(v)} mg/dL`;
  if (col === "fasting blood sugar") return Math.round(v) === 1 ? "> 120 mg/dL" : "≤ 120 mg/dL";
  if (col === "resting ecg") return ECG_LABELS[Math.round(v)] ?? String(v);
  if (col === "max heart rate") return `${Math.round(v)} bpm`;
  if (col === "exercise angina") return Math.round(v) === 1 ? "Muncul nyeri/sesak" : "Tidak ada nyeri";
  if (col === "oldpeak") return `${Number(v).toFixed(1)} mm`;
  if (col === "ST slope") {
    return (
      { 1: "Menanjak (Normal)", 2: "Mendatar (Flat)", 3: "Menurun" }[Math.round(v)] ?? String(v)
    );
  }
  return String(v);
}

function computeLocalFeatureImpacts(raw: RawPatient, baseProb: number): FeatureImpact[] {
  const rows: FeatureImpact[] = Object.entries(FEATURE_LABELS_PATIENT).map(([col, labelId]) => {
    const alt: RawPatient = {
      ...raw,
      [col]: HEALTHY_REFERENCE[col as keyof RawPatient],
    };
    const altProb = runSvmPredictRaw(alt).prob_sakit;
    const deltaPct = (baseProb - altProb) * 100.0;
    return {
      feature: labelId,
      column: col,
      patient_value: formatPatientValue(col, raw),
      delta_pct: Number(deltaPct.toFixed(1)),
      abs_delta: Number(Math.abs(deltaPct).toFixed(2)),
    };
  });
  rows.sort((a, b) => b.abs_delta - a.abs_delta);
  const active = rows.filter((r) => r.abs_delta >= 0.2).slice(0, 7);
  return active.length > 0 ? active : rows.slice(0, 5);
}

function buildPatientFindings(raw: RawPatient, fe: Record<string, number>): PatientFinding[] {
  const items: PatientFinding[] = [];
  const cp = raw["chest pain type"];
  const ang = raw["exercise angina"];

  if (cp === 4 && ang === 1) {
    items.push({
      kind: "risk",
      title: "Sesak / Berat Saat Aktivitas Meski Tanpa Nyeri Tajam",
      detail:
        "Pola ini sering berkaitan dengan kurangnya aliran darah ke otot jantung saat bekerja lebih keras.",
    });
  } else if (cp === 4) {
    items.push({
      kind: "warn",
      title: "Tanpa Nyeri Dada Khas",
      detail:
        "Gangguan jantung koroner tidak selalu disertai nyeri dada tajam; banyak kasus terdeteksi justru dari hasil tensi, lab, dan EKG.",
    });
  } else if (ang === 1) {
    items.push({
      kind: "risk",
      title: "Muncul Nyeri / Sesak Saat Aktivitas",
      detail:
        "Menandakan jantung membutuhkan pasokan oksigen lebih banyak ketika Anda bergerak atau berolahraga.",
    });
  } else {
    items.push({
      kind: "good",
      title: "Tidak Ada Keluhan Nyeri Saat Beraktivitas",
      detail: "Jantung Anda merespons beban aktivitas harian tanpa keluhan angina.",
    });
  }

  const oldp = raw.oldpeak;
  const slope = raw["ST slope"];
  const slopeWord = slope === 2 ? "Mendatar" : "Menurun";
  if ((slope === 2 || slope === 3) && oldp >= 1.5) {
    items.push({
      kind: "risk",
      title: `Perubahan Segmen ST pada EKG (${oldp.toFixed(1)} mm, ${slopeWord})`,
      detail:
        "Merupakan tanda penting adanya hambatan aliran darah koroner yang perlu dikonfirmasi dokter.",
    });
  } else if (slope === 2 || slope === 3) {
    items.push({
      kind: "warn",
      title: `Gelombang Segmen ST ${slopeWord}`,
      detail: "Pola rekaman jantung ini patut dikonsultasikan lebih lanjut kepada dokter.",
    });
  } else {
    items.push({
      kind: "good",
      title: "Pola Segmen ST Normal (Menanjak)",
      detail:
        "Gambaran listrik jantung saat aktivitas tidak menunjukkan penurunan segmen ST yang mengkhawatirkan.",
    });
  }

  const bp = raw["resting bp s"];
  const chol = raw.cholesterol;
  if (bp === 0 || chol === 0) {
    items.push({
      kind: "warn",
      title: "Sebagian Data Lab Belum Diisi",
      detail:
        "Sistem memakai nilai rata-rata sementara. Lengkapi dengan angka tensi & kolesterol asli Anda untuk hasil lebih akurat.",
    });
  } else {
    if (bp >= 140) {
      items.push({
        kind: "risk",
        title: `Tekanan Darah Tinggi (${Math.round(bp)} mmHg)`,
        detail: "Membuat otot jantung bekerja lebih berat memompa darah.",
      });
    } else if (bp >= 130) {
      items.push({
        kind: "warn",
        title: `Tekanan Darah Mulai Meningkat (${Math.round(bp)} mmHg)`,
        detail: "Sebaiknya mulai kurangi konsumsi garam dan pantau berkala.",
      });
    } else {
      items.push({
        kind: "good",
        title: `Tekanan Darah Terjaga (${Math.round(bp)} mmHg)`,
        detail: "Berada dalam batas aman.",
      });
    }

    if (chol >= 240) {
      items.push({
        kind: "risk",
        title: `Kolesterol Total Tinggi (${Math.round(chol)} mg/dL)`,
        detail: "Berisiko memicu penumpukan plak pada pembuluh darah jantung.",
      });
    } else if (chol >= 200) {
      items.push({
        kind: "warn",
        title: `Kolesterol Cukup Tinggi (${Math.round(chol)} mg/dL)`,
        detail: "Disarankan cek rincian kolesterol jahat (LDL) dan kolesterol baik (HDL).",
      });
    } else {
      items.push({
        kind: "good",
        title: `Kolesterol Terkendali (${Math.round(chol)} mg/dL)`,
        detail: "Di bawah batas 200 mg/dL.",
      });
    }
  }

  const hrRatio = fe.hr_reserve_ratio ?? 0;
  if (hrRatio < 0.78) {
    items.push({
      kind: "warn",
      title: `Detak Jantung Puncak Cenderung Rendah (${Math.round(raw["max heart rate"])} bpm)`,
      detail: "Di bawah rata-rata kapasitas detak jantung untuk usia Anda.",
    });
  } else if (hrRatio >= 0.85) {
    items.push({
      kind: "good",
      title: `Kebugaran Detak Jantung Baik (${Math.round(raw["max heart rate"])} bpm)`,
      detail: "Kapasitas detak jantung Anda sesuai dengan target usia.",
    });
  }

  if (raw["fasting blood sugar"] === 1) {
    items.push({
      kind: "warn",
      title: "Gula Darah Puasa > 120 mg/dL",
      detail: "Gula darah tinggi dapat mempercepat kekakuan pembuluh darah jantung.",
    });
  }

  return items;
}

function buildDoctorDiscussionPoints(raw: RawPatient, label: number): string[] {
  const pts: string[] = [];
  if (label === 1) {
    pts.push(
      "Tanyakan kepada dokter apakah Anda memerlukan pemeriksaan lanjutan seperti EKG Treadmill (uji beban) atau Ekokardiografi (USG jantung) untuk memastikan kondisi pembuluh koroner."
    );
  }
  if (raw["ST slope"] === 2 || raw["ST slope"] === 3 || raw.oldpeak >= 1.0) {
    pts.push(
      `Minta penjelasan dokter mengenai catatan segmen ST (${raw.oldpeak.toFixed(1)} mm, ${SLOPE_LABELS[raw["ST slope"]]}) pada hasil EKG Anda.`
    );
  }
  if (raw["chest pain type"] === 4 && label === 1) {
    pts.push(
      "Sampaikan bahwa meski Anda tidak merasakan nyeri dada tajam, Anda ingin memastikan apakah ada tanda penyempitan pembuluh darah tanpa gejala (silent ischemia)."
    );
  }
  if (raw["resting bp s"] >= 135 || raw.cholesterol >= 220 || raw["fasting blood sugar"] === 1) {
    pts.push(
      "Diskusikan target angka aman untuk tekanan darah, kolesterol LDL, dan gula darah, serta apakah cukup dengan perbaikan pola makan atau perlu obat rutin."
    );
  }
  if (pts.length === 0) {
    pts.push(
      "Tanyakan jadwal pemeriksaan kesehatan rutin berikutnya (setiap 6–12 bulan) serta jenis olahraga yang paling sesuai untuk menjaga kesehatan jantung Anda."
    );
  }
  return pts;
}

function buildRadarData(raw: RawPatient, fe: Record<string, number>): RadarPoint[] {
  const axes = [
    "Usia",
    "Tekanan Darah",
    "Kolesterol",
    "Rendahnya HR",
    "Penurunan ST",
    "Akumulasi Risiko",
  ];

  const norm = (
    ageV: number,
    bpV: number,
    cholV: number,
    hrV: number,
    oldpV: number,
    framV: number
  ) => {
    const bpEff = bpV <= 0 ? 130.0 : bpV;
    const cholEff = cholV <= 0 ? 238.0 : cholV;
    return [
      Number(clip(((ageV - 25.0) / 55.0) * 100.0, 0, 100).toFixed(1)),
      Number(clip(((bpEff - 90.0) / 100.0) * 100.0, 0, 100).toFixed(1)),
      Number(clip(((cholEff - 120.0) / 260.0) * 100.0, 0, 100).toFixed(1)),
      Number(clip(((200.0 - hrV) / 130.0) * 100.0, 0, 100).toFixed(1)),
      Number(clip((Math.max(0, oldpV) / 4.0) * 100.0, 0, 100).toFixed(1)),
      Number(clip((framV / 5.0) * 100.0, 0, 100).toFixed(1)),
    ];
  };

  const hMed = BUNDLE.cohort_medians.healthy;
  const sMed = BUNDLE.cohort_medians.sick;

  const pVals = norm(
    raw.age,
    raw["resting bp s"],
    raw.cholesterol,
    raw["max heart rate"],
    raw.oldpeak,
    fe.framingham_proxy_score ?? 0
  );
  const hVals = norm(
    hMed.age,
    hMed["resting bp s"],
    hMed.cholesterol,
    hMed["max heart rate"],
    hMed.oldpeak,
    hMed.framingham_proxy_score
  );
  const sVals = norm(
    sMed.age,
    sMed["resting bp s"],
    sMed.cholesterol,
    sMed["max heart rate"],
    sMed.oldpeak,
    sMed.framingham_proxy_score
  );

  return axes.map((metric, i) => ({
    metric,
    patient: pVals[i],
    healthy: hVals[i],
    sick: sVals[i],
  }));
}

export function predictPatientFull(payload: Partial<PatientInput>): PredictionResponse {
  const raw = toRawPatient(payload);
  const res = runSvmPredictRaw(raw, payload.threshold);
  const probSakit = res.prob_sakit;
  const threshold = res.threshold;
  const fe = res.engineered_features;

  let zone: "safe" | "warn" | "high" = "safe";
  let zone_pill = "INDIKASI RISIKO RENDAH";
  let zone_heading = "Risiko Penyakit Jantung Saat Ini Rendah";
  let recommendation =
    "Parameter yang Anda masukkan tidak mengarah pada tanda bahaya penyakit jantung koroner saat ini. Pertahankan pola hidup sehat dan tetap lakukan kontrol berkala bersama dokter.";

  if (probSakit >= Math.max(0.65, threshold + 0.25)) {
    zone = "high";
    zone_pill = "RISIKO TINGGI · SEGERA KONSULTASI DOKTER";
    zone_heading = "Indikasi Risiko Tinggi Penyakit Jantung";
    recommendation =
      "Hasil pemeriksaan Anda memiliki kemiripan kuat dengan pola gangguan jantung koroner. Segera bawa hasil ini ke dokter atau spesialis jantung (Sp.JP) untuk pemeriksaan diagnostik pasti.";
  } else if (res.label === 1) {
    zone = "warn";
    zone_pill = "PERLU PEMERIKSAAN KONFIRMASI DOKTER";
    zone_heading = "Ditemukan Tanda Risiko yang Perlu Dikonfirmasi";
    recommendation =
      "Beberapa parameter Anda melewati batas aman skrining awal. Jadwalkan konsultasi dokter untuk memastikan apakah diperlukan rekam jantung ulang atau pemeriksaan lab lanjutan.";
  }

  return {
    label: res.label,
    prob_sehat: res.prob_sehat,
    prob_sakit: probSakit,
    threshold,
    model_name: res.model_name,
    zone,
    zone_pill,
    zone_heading,
    recommendation,
    engineered_features: fe,
    impacts: computeLocalFeatureImpacts(raw, probSakit),
    findings: buildPatientFindings(raw, fe),
    doctor_points: buildDoctorDiscussionPoints(raw, res.label),
    radar: buildRadarData(raw, fe),
  };
}

export function simulateImprovementFull(body: {
  base: Partial<PatientInput>;
  target_bp: number;
  target_chol: number;
  target_hr: number;
  resolve_ischemia: boolean;
}): SimulationResponse {
  const baseRaw = toRawPatient(body.base);
  const baseRes = runSvmPredictRaw(baseRaw, body.base.threshold);

  const simRaw: RawPatient = {
    ...baseRaw,
    "resting bp s": Number(body.target_bp),
    cholesterol: Number(body.target_chol),
    "max heart rate": Number(body.target_hr),
    "fasting blood sugar": 0,
  };

  if (body.resolve_ischemia) {
    simRaw["exercise angina"] = 0;
    simRaw.oldpeak = Math.min(0.2, baseRaw.oldpeak);
    simRaw["ST slope"] = 1;
  }

  const simRes = runSvmPredictRaw(simRaw, body.base.threshold);
  const deltaPct = (simRes.prob_sakit - baseRes.prob_sakit) * 100.0;

  return {
    base_prob: baseRes.prob_sakit,
    sim_prob: simRes.prob_sakit,
    delta_pct: Number(deltaPct.toFixed(1)),
    sim_label: simRes.label,
    sim_category: simRes.label === 0 ? "Risiko Rendah" : "Perlu Konfirmasi",
    applied_values: {
      resting_bp_s: Math.round(simRaw["resting bp s"]),
      cholesterol: Math.round(simRaw.cholesterol),
      max_heart_rate: Math.round(simRaw["max heart rate"]),
      fasting_blood_sugar: simRaw["fasting blood sugar"],
      exercise_angina: simRaw["exercise angina"],
      oldpeak: Number(simRaw.oldpeak.toFixed(1)),
      st_slope: simRaw["ST slope"],
    },
  };
}

export function batchPredictCsv(csvText: string): BatchRow[] {
  const lines = csvText
    .replace(/\r\n/g, "\n")
    .split("\n")
    .map((l) => l.trim())
    .filter(Boolean);
  if (lines.length < 2) {
    throw new Error("File CSV kosong atau tidak memiliki baris data.");
  }

  const delim = lines[0].includes(";") && !lines[0].includes(",") ? ";" : ",";
  const headers = lines[0].split(delim).map((h) => h.trim().replace(/^"|"$/g, ""));

  const reqCols = Object.keys(FEATURE_LABELS_PATIENT);
  const missing = reqCols.filter((c) => !headers.includes(c));
  if (missing.length > 0) {
    throw new Error(`Kolom CSV tidak lengkap. Kolom yang kurang: ${missing.join(", ")}`);
  }

  const colIdx = Object.fromEntries(headers.map((h, i) => [h, i]));
  const thr = Number(BUNDLE.meta.decision_threshold ?? 0.35);
  const rows: BatchRow[] = [];

  for (let i = 1; i < Math.min(lines.length, 201); i++) {
    const parts = lines[i].split(delim).map((v) => v.trim().replace(/^"|"$/g, "").replace(",", "."));
    if (parts.length < headers.length) continue;

    const getNum = (col: string) => Number(parts[colIdx[col]]);
    const raw: RawPatient = {
      age: getNum("age"),
      sex: Math.round(getNum("sex")),
      "chest pain type": Math.round(getNum("chest pain type")),
      "resting bp s": getNum("resting bp s"),
      cholesterol: getNum("cholesterol"),
      "fasting blood sugar": Math.round(getNum("fasting blood sugar")),
      "resting ecg": Math.round(getNum("resting ecg")),
      "max heart rate": getNum("max heart rate"),
      "exercise angina": Math.round(getNum("exercise angina")),
      oldpeak: getNum("oldpeak"),
      "ST slope": Math.round(getNum("ST slope")),
    };

    const out = runSvmPredictRaw(raw, thr);
    const item: BatchRow = {
      no: rows.length + 1,
      age: Math.round(raw.age),
      sex: raw.sex === 1 ? "Laki-laki" : "Perempuan",
      bp: Math.round(raw["resting bp s"]),
      cholesterol: Math.round(raw.cholesterol),
      risk_pct: Number((out.prob_sakit * 100.0).toFixed(1)),
      prediction: out.label === 1 ? "Perlu Konfirmasi" : "Risiko Rendah",
      label: out.label,
    };

    if ("target" in colIdx && parts[colIdx.target] !== "") {
      const actual = Math.round(Number(parts[colIdx.target]));
      item.actual = actual === 1 ? "Sakit" : "Sehat";
      item.correct = actual === out.label;
    }

    rows.push(item);
  }

  return rows;
}

export function getHealthPayload() {
  return {
    status: "ok",
    runtime: "nextjs-serverless-svm",
    best_model: BUNDLE.meta.best_model,
    best_model_scenario: BUNDLE.meta.best_model_scenario,
    decision_threshold: BUNDLE.meta.decision_threshold,
    best_metrics: BUNDLE.meta.best_metrics,
    dataset_records: BUNDLE.dataset_stats.total,
  };
}

export function getDatasetStatsPayload() {
  return BUNDLE.dataset_stats;
}

export function getModelArenaPayload() {
  return BUNDLE.model_arena;
}

export function getBatchDemoPayload() {
  return { rows: BUNDLE.batch_demo };
}
