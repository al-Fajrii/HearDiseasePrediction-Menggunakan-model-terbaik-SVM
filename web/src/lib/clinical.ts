export interface PatientInput {
  age: number;
  sex: number; // 1 = Laki-laki, 0 = Perempuan
  chest_pain_type: number; // 1..4
  resting_bp_s: number;
  cholesterol: number;
  fasting_blood_sugar: number; // 0 | 1
  resting_ecg: number; // 0 | 1 | 2
  max_heart_rate: number;
  exercise_angina: number; // 0 | 1
  oldpeak: number;
  st_slope: number; // 1 | 2 | 3
  threshold: number;
}

export interface FeatureImpact {
  feature: string;
  column: string;
  patient_value: string;
  delta_pct: number;
  abs_delta: number;
}

export interface PatientFinding {
  kind: "risk" | "warn" | "good";
  title: string;
  detail: string;
}

export interface RadarPoint {
  metric: string;
  patient: number;
  healthy: number;
  sick: number;
}

export interface PredictionResponse {
  label: number;
  prob_sehat: number;
  prob_sakit: number;
  threshold: number;
  model_name: string;
  zone: "safe" | "warn" | "high";
  zone_pill: string;
  zone_heading: string;
  recommendation: string;
  engineered_features: Record<string, number>;
  impacts: FeatureImpact[];
  findings: PatientFinding[];
  doctor_points: string[];
  radar: RadarPoint[];
}

export interface SimulationResponse {
  base_prob: number;
  sim_prob: number;
  delta_pct: number;
  sim_label: number;
  sim_category: string;
  applied_values: {
    resting_bp_s: number;
    cholesterol: number;
    max_heart_rate: number;
    fasting_blood_sugar: number;
    exercise_angina: number;
    oldpeak: number;
    st_slope: number;
  };
}

export interface DatasetStatsResponse {
  total: number;
  n_pos: number;
  n_neg: number;
  pct_pos: number;
  pct_neg: number;
  recall: number;
  chest_pain_breakdown: { label: string; sakit: number; sehat: number }[];
  distributions: Record<
    string,
    {
      label: string;
      median_sehat: number;
      median_sakit: number;
      bins: { bin: string; range: string; sehat: number; sakit: number }[];
    }
  >;
}

export interface ModelRow {
  model: string;
  nama?: string;
  scenario: string;
  clinical_score: number;
  acc_test: number;
  bal_acc?: number;
  precision: number;
  recall: number;
  f1: number;
  f2: number;
  mcc?: number;
  roc_auc: number;
  pr_auc: number;
  tp?: number;
  tn?: number;
  fp?: number;
  fn: number;
  f1_gap?: number;
  cv_f1_val: number | null;
  status: string;
}

export interface ModelArenaResponse {
  total_models: number;
  champion: {
    model: string;
    scenario: string;
    recall: number;
    f1: number;
    roc_auc: number;
    acc_test: number;
    precision: number;
    status: string;
    tp: number;
    tn: number;
    fp: number;
    fn: number;
  };
  models: ModelRow[];
  figures: { filename: string; title: string; caption: string; url: string }[];
}

export interface BatchRow {
  no: number;
  age: number;
  sex: string;
  bp: number;
  cholesterol: number;
  risk_pct: number;
  prediction: string;
  label: number;
  actual?: string;
  correct?: boolean;
}

export const CP_PATIENT_LABELS: Record<number, string> = {
  2: "Nyeri dada ringan / tidak menentu",
  3: "Nyeri bukan dari jantung (otot / lambung)",
  1: "Dada terasa ditekan / berat saat beraktivitas",
  4: "Tidak ada nyeri dada khas (hanya mudah lelah / sesak)",
};

export const CP_DOCTOR_LABELS: Record<number, string> = {
  1: "Typical Angina (Nyeri dada khas saat beban)",
  2: "Atypical Angina (Nyeri dada tidak khas)",
  3: "Non-Anginal Pain (Nyeri non-kardiak)",
  4: "Asymptomatic (Tanpa nyeri dada khas)",
};

export const ECG_LABELS: Record<number, string> = {
  0: "Normal",
  1: "Kelainan Gelombang ST-T",
  2: "Penebalan Otot Jantung Kiri (LVH)",
};

export const SLOPE_LABELS: Record<number, string> = {
  1: "Menanjak / Normal (Upsloping)",
  2: "Mendatar (Flat)",
  3: "Menurun (Downsloping)",
};

export interface PresetProfile {
  id: string;
  badge: string;
  dotColor: string;
  title: string;
  desc: string;
  data: Omit<PatientInput, "threshold">;
}

export const PRESETS: PresetProfile[] = [
  {
    id: "sehat",
    badge: "Kondisi Bugar",
    dotColor: "#059669",
    title: "Kondisi Sehat & Aktif",
    desc: "Tekanan darah & kolesterol normal, tidak ada keluhan nyeri saat olahraga.",
    data: {
      age: 36,
      sex: 0,
      chest_pain_type: 2,
      resting_bp_s: 116,
      cholesterol: 186,
      fasting_blood_sugar: 0,
      resting_ecg: 0,
      max_heart_rate: 174,
      exercise_angina: 0,
      oldpeak: 0.0,
      st_slope: 1,
    },
  },
  {
    id: "waspada",
    badge: "Tensi & Kolesterol Tinggi",
    dotColor: "#D97706",
    title: "Tensi & Kolesterol Cukup Tinggi",
    desc: "Tidak nyeri saat olahraga, namun tekanan darah 160 mmHg & segmen ST mendatar.",
    data: {
      age: 49,
      sex: 0,
      chest_pain_type: 3,
      resting_bp_s: 160,
      cholesterol: 242,
      fasting_blood_sugar: 0,
      resting_ecg: 0,
      max_heart_rate: 152,
      exercise_angina: 0,
      oldpeak: 1.0,
      st_slope: 2,
    },
  },
  {
    id: "silent",
    badge: "Mudah Sesak Tanpa Nyeri",
    dotColor: "#EA580C",
    title: "Mudah Sesak Tanpa Nyeri Khas",
    desc: "Dada tidak nyeri tajam saat istirahat, tetapi terasa berat/sesak saat beraktivitas.",
    data: {
      age: 51,
      sex: 1,
      chest_pain_type: 4,
      resting_bp_s: 138,
      cholesterol: 228,
      fasting_blood_sugar: 0,
      resting_ecg: 0,
      max_heart_rate: 112,
      exercise_angina: 1,
      oldpeak: 1.5,
      st_slope: 2,
    },
  },
  {
    id: "tinggi",
    badge: "Keluhan & EKG Menurun",
    dotColor: "#DC2626",
    title: "Keluhan Berat & Hasil EKG Menurun",
    desc: "Tensi, kolesterol, & gula darah tinggi disertai penurunan segmen ST pada EKG.",
    data: {
      age: 58,
      sex: 1,
      chest_pain_type: 4,
      resting_bp_s: 152,
      cholesterol: 278,
      fasting_blood_sugar: 1,
      resting_ecg: 1,
      max_heart_rate: 118,
      exercise_angina: 1,
      oldpeak: 2.4,
      st_slope: 2,
    },
  },
];

export const DEFAULT_PATIENT: PatientInput = {
  ...PRESETS[1].data,
  threshold: 0.35,
};

export function classifyBpHint(bp: number): { kind: "ok" | "warn" | "bad"; text: string } {
  if (bp === 0) return { kind: "warn", text: "Belum diisi (0) → estimasi rata-rata 130 mmHg" };
  if (bp < 120) return { kind: "ok", text: `Normal (${bp} mmHg)` };
  if (bp < 130) return { kind: "ok", text: `Normal cenderung tinggi (${bp} mmHg)` };
  if (bp < 140) return { kind: "warn", text: `Pra-hipertensi (${bp} mmHg)` };
  return { kind: "bad", text: `Tekanan darah tinggi (${bp} mmHg)` };
}

export function classifyCholHint(chol: number): { kind: "ok" | "warn" | "bad"; text: string } {
  if (chol === 0) return { kind: "warn", text: "Belum diisi (0) → estimasi rata-rata 238 mg/dL" };
  if (chol < 200) return { kind: "ok", text: `Normal (${chol} mg/dL)` };
  if (chol < 240) return { kind: "warn", text: `Cukup tinggi (${chol} mg/dL)` };
  return { kind: "bad", text: `Kolesterol tinggi (${chol} mg/dL)` };
}

export function classifyHrHint(hr: number, age: number): { kind: "ok" | "warn" | "bad"; text: string } {
  const targetMax = Math.max(220 - age, 100);
  const ratio = hr / targetMax;
  const pct = Math.round(ratio * 100);
  if (ratio >= 0.85) return { kind: "ok", text: `Respons detak jantung baik (${pct}% target usia)` };
  if (ratio >= 0.75) return { kind: "warn", text: `Respons detak jantung cukup (${pct}% target usia)` };
  return { kind: "bad", text: `Detak jantung olahraga rendah (${pct}% target usia)` };
}

export function ekgChoiceFromPatient(p: PatientInput): number {
  if (p.st_slope === 1 && p.oldpeak < 0.8) return 0;
  if ((p.st_slope === 2 || p.st_slope === 3) && p.oldpeak >= 1.8) return 2;
  return 1;
}

export function generateReportHtml(patient: PatientInput, res: PredictionResponse): string {
  const now = new Date();
  const ts = now.toLocaleString("id-ID", {
    day: "2-digit",
    month: "short",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
  const probPct = (res.prob_sakit * 100).toFixed(1);
  const badgeBg = res.zone === "high" ? "#FDECEC" : res.zone === "warn" ? "#FEF6E0" : "#EFF6FF";
  const badgeFg = res.zone === "high" ? "#991B1B" : res.zone === "warn" ? "#92400E" : "#0F172A";

  const findingsLi = res.findings
    .map((f) => `<li style="margin-bottom:6px;"><b>${f.title}:</b> ${f.detail}</li>`)
    .join("");
  const docLi = res.doctor_points.map((pt) => `<li style="margin-bottom:6px;">${pt}</li>`).join("");

  return `<!DOCTYPE html>
<html lang="id">
<head>
<meta charset="utf-8">
<title>Ringkasan Evaluasi Jantung — CardioCDSS</title>
<style>
  body { font-family: 'Segoe UI', Arial, sans-serif; background:#F8FAFC; color:#0F172A; max-width:780px; margin:24px auto; padding:24px; }
  .box { background:#FFFFFF; border:1px solid #E2E8F0; border-radius:16px; padding:18px 22px; margin-bottom:14px; }
  .verdict { background:${badgeBg}; color:${badgeFg}; border-radius:14px; padding:16px 20px; margin-bottom:14px; }
  table { width:100%; border-collapse:collapse; font-size:14px; }
  th, td { text-align:left; padding:8px 10px; border-bottom:1px solid #F1F5F9; }
  th { color:#475569; font-size:12px; text-transform:uppercase; }
  .foot { font-size:12px; color:#475569; text-align:center; margin-top:18px; line-height:1.5; }
</style>
</head>
<body>
  <div class="box">
    <div style="display:flex;justify-content:space-between;align-items:center;">
      <h2 style="margin:0;color:#1976D2;">♥ Ringkasan Evaluasi Kesehatan Jantung</h2>
      <span style="font-size:12px;color:#475569;">${ts}</span>
    </div>
    <p style="margin:6px 0 0 0;font-size:13px;color:#475569;">Dokumen pendamping untuk dibawa saat konsultasi dokter</p>
  </div>
  <div class="verdict">
    <div style="font-size:12px;font-weight:700;text-transform:uppercase;">Hasil Evaluasi Awal</div>
    <div style="font-size:23px;font-weight:800;margin:4px 0;">${res.zone_heading} (${probPct}%)</div>
    <div style="font-size:14px;">${res.recommendation}</div>
  </div>
  <div class="box">
    <h3 style="margin-top:0;font-size:16px;">Data Pemeriksaan Anda</h3>
    <table>
      <tr><th>Pemeriksaan</th><th>Nilai Anda</th><th>Pemeriksaan</th><th>Nilai Anda</th></tr>
      <tr><td>Usia / Jenis Kelamin</td><td>${patient.age} thn / ${patient.sex === 1 ? "Laki-laki" : "Perempuan"}</td><td>Detak Jantung Maks</td><td>${patient.max_heart_rate} bpm</td></tr>
      <tr><td>Keluhan Dada</td><td>${CP_DOCTOR_LABELS[patient.chest_pain_type]}</td><td>Nyeri Saat Aktivitas</td><td>${patient.exercise_angina === 1 ? "Ya" : "Tidak"}</td></tr>
      <tr><td>Tekanan Darah</td><td>${patient.resting_bp_s === 0 ? "Estimasi 130 mmHg" : `${patient.resting_bp_s} mmHg`}</td><td>Hasil EKG Istirahat</td><td>${ECG_LABELS[patient.resting_ecg]}</td></tr>
      <tr><td>Kolesterol Total</td><td>${patient.cholesterol === 0 ? "Estimasi 238 mg/dL" : `${patient.cholesterol} mg/dL`}</td><td>Segmen ST (EKG)</td><td>${patient.oldpeak.toFixed(1)} mm (${SLOPE_LABELS[patient.st_slope]})</td></tr>
      <tr><td>Gula Darah Puasa</td><td>${patient.fasting_blood_sugar === 1 ? "> 120 mg/dL" : "≤ 120 mg/dL"}</td><td>Status Skrining</td><td>${res.label === 1 ? "Perlu Konfirmasi Dokter" : "Risiko Rendah"}</td></tr>
    </table>
  </div>
  <div class="box">
    <h3 style="margin-top:0;font-size:16px;">Catatan Kondisi Anda</h3>
    <ul style="font-size:14px;line-height:1.55;padding-left:18px;margin-bottom:0;">${findingsLi}</ul>
  </div>
  <div class="box">
    <h3 style="margin-top:0;font-size:16px;">Hal yang Dapat Ditanyakan kepada Dokter</h3>
    <ul style="font-size:14px;line-height:1.55;padding-left:18px;margin-bottom:0;">${docLi}</ul>
  </div>
  <div class="foot">
    Catatan Penting: Hasil evaluasi ini berfungsi sebagai alat bantu informasi pendamping konsultasi dan <b>bukan pengganti diagnosis resmi dokter</b>.<br>
    CardioCDSS · Universitas Dian Nuswantoro Semarang
  </div>
</body>
</html>`;
}
