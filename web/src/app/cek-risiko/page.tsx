"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import {
  Download,
  FileText,
  HeartPulse,
  MessageSquare,
  SlidersHorizontal,
  Sparkles,
  Stethoscope,
  AlertCircle,
  CheckCircle2,
  AlertTriangle,
  ChevronDown,
  ChevronUp,
  RefreshCw,
  BarChart2,
} from "lucide-react";
import {
  CP_DOCTOR_LABELS,
  CP_PATIENT_LABELS,
  DEFAULT_PATIENT,
  ECG_LABELS,
  PRESETS,
  SLOPE_LABELS,
  classifyBpHint,
  classifyCholHint,
  classifyHrHint,
  ekgChoiceFromPatient,
  generateReportHtml,
  type PatientInput,
  type PredictionResponse,
  type SimulationResponse,
} from "@/lib/clinical";
import { RiskGauge } from "@/components/RiskGauge";
import { EkgMonitor } from "@/components/EkgMonitor";
import { FeatureImpactChart } from "@/components/FeatureImpactChart";
import { PatientRadarChart } from "@/components/PatientRadarChart";
import { EASE_SMOOTH, MotionFadeIn } from "@/components/MotionPrimitives";

function VitalBadge({ kind, text }: { kind: "ok" | "warn" | "bad"; text: string }) {
  const styles = {
    ok: "bg-[#ECFDF5] text-[#065F46] border-[#A7F3D0]",
    warn: "bg-[#FEF6E0] text-[#92400E] border-[#F4DFA2]",
    bad: "bg-[#FEF2F2] text-[#991B1B] border-[#FECACA]",
  }[kind];

  return (
    <span
      className={`inline-flex items-center gap-1.5 text-[10.5px] font-semibold px-2 py-0.5 rounded-full border mt-1.5 ${styles}`}
    >
      <span
        className={`w-1.5 h-1.5 rounded-full shrink-0 ${
          kind === "ok" ? "bg-[#059669]" : kind === "warn" ? "bg-[#D97706]" : "bg-[#DC2626]"
        }`}
      />
      <span className="truncate">{text}</span>
    </span>
  );
}

export default function RiskCheckerPage() {
  const [patient, setPatient] = useState<PatientInput>(DEFAULT_PATIENT);
  const [activePresetId, setActivePresetId] = useState<string | null>("waspada");
  const [inputMode, setInputMode] = useState<"basic" | "full">("basic");
  const [showThreshold, setShowThreshold] = useState(false);
  const [activeSubTab, setActiveSubTab] = useState<"impact" | "summary" | "improve" | "detail">(
    "impact"
  );

  const [prediction, setPrediction] = useState<PredictionResponse | null>(null);
  const [loadingPred, setLoadingPred] = useState(true);
  const [apiError, setApiError] = useState<string | null>(null);

  // What-if simulation state
  const [simBp, setSimBp] = useState(120);
  const [simChol, setSimChol] = useState(185);
  const [simHr, setSimHr] = useState(158);
  const [simResolveIschemia, setSimResolveIschemia] = useState(true);
  const [simResult, setSimResult] = useState<SimulationResponse | null>(null);

  const debounceRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const simDebounceRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  const updateField = <K extends keyof PatientInput>(key: K, value: PatientInput[K]) => {
    setPatient((prev) => ({ ...prev, [key]: value }));
    setActivePresetId(null);
  };

  const applyPreset = (presetId: string) => {
    const p = PRESETS.find((item) => item.id === presetId);
    if (!p) return;
    setPatient((prev) => ({ ...p.data, threshold: prev.threshold }));
    setActivePresetId(presetId);
  };

  useEffect(() => {
    setSimBp(
      patient.resting_bp_s > 125
        ? Math.min(120, patient.resting_bp_s)
        : Math.max(90, patient.resting_bp_s)
    );
    setSimChol(
      patient.cholesterol > 195
        ? Math.min(185, patient.cholesterol)
        : Math.max(120, patient.cholesterol)
    );
    setSimHr(
      patient.max_heart_rate < 150
        ? Math.max(158, patient.max_heart_rate)
        : patient.max_heart_rate
    );
    setSimResolveIschemia(patient.exercise_angina === 1 || patient.st_slope !== 1);
  }, [
    patient.resting_bp_s,
    patient.cholesterol,
    patient.max_heart_rate,
    patient.exercise_angina,
    patient.st_slope,
  ]);

  const fetchPrediction = useCallback(async (payload: PatientInput) => {
    try {
      setApiError(null);
      const res = await fetch("/api/ml/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data: PredictionResponse = await res.json();
      setPrediction(data);
    } catch {
      setApiError("Gagal memuat evaluasi risiko. Coba muat ulang halaman.");
    } finally {
      setLoadingPred(false);
    }
  }, []);

  useEffect(() => {
    if (debounceRef.current) clearTimeout(debounceRef.current);
    debounceRef.current = setTimeout(() => {
      fetchPrediction(patient);
    }, 120);
    return () => {
      if (debounceRef.current) clearTimeout(debounceRef.current);
    };
  }, [patient, fetchPrediction]);

  useEffect(() => {
    if (activeSubTab !== "improve") return;
    if (simDebounceRef.current) clearTimeout(simDebounceRef.current);
    simDebounceRef.current = setTimeout(async () => {
      try {
        const res = await fetch("/api/ml/simulate", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            base: patient,
            target_bp: simBp,
            target_chol: simChol,
            target_hr: simHr,
            resolve_ischemia: simResolveIschemia,
          }),
        });
        if (res.ok) {
          const data: SimulationResponse = await res.json();
          setSimResult(data);
        }
      } catch {
        // handled by main API error
      }
    }, 120);
    return () => {
      if (simDebounceRef.current) clearTimeout(simDebounceRef.current);
    };
  }, [activeSubTab, patient, simBp, simChol, simHr, simResolveIschemia]);

  const handleDownloadReport = () => {
    if (!prediction) return;
    const htmlContent = generateReportHtml(patient, prediction);
    const blob = new Blob([htmlContent], { type: "text/html;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    const now = new Date();
    const stamp = `${now.getFullYear()}${String(now.getMonth() + 1).padStart(2, "0")}${String(now.getDate()).padStart(2, "0")}_${String(now.getHours()).padStart(2, "0")}${String(now.getMinutes()).padStart(2, "0")}`;
    a.href = url;
    a.download = `ringkasan_jantung_${stamp}.html`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const applySimulationToForm = () => {
    if (!simResult) return;
    setPatient((prev) => ({
      ...prev,
      ...simResult.applied_values,
    }));
    setActivePresetId(null);
    setActiveSubTab("impact");
  };

  const bpHint = classifyBpHint(patient.resting_bp_s);
  const cholHint = classifyCholHint(patient.cholesterol);
  const hrHint = classifyHrHint(patient.max_heart_rate, patient.age);
  const ekgChoice = ekgChoiceFromPatient(patient);

  const fe = prediction?.engineered_features ?? {};
  const fram = fe.framingham_proxy_score ?? 0;
  const hrr = fe.hr_reserve_ratio ?? 0;
  const stIsc = fe.st_ischemia_score ?? 0;
  const rpp = fe.rpp_index ?? 0;

  const feCards = [
    {
      name: "Skor Faktor Risiko Utama",
      value: `${Math.round(fram)} / 5`,
      tag: fram <= 1 ? "Rendah" : fram <= 2 ? "Sedang" : "Tinggi",
      tone: fram <= 1 ? "emerald" : fram <= 2 ? "gold" : "crimson",
      note: "Usia ≥50, tensi ≥140, kolesterol ≥240, gula tinggi, laki-laki",
    },
    {
      name: "Kebugaran Detak Jantung",
      value: `${Math.round(hrr * 100)}%`,
      tag: hrr >= 0.85 ? "Baik" : hrr >= 0.78 ? "Cukup" : "Rendah",
      tone: hrr >= 0.85 ? "emerald" : hrr >= 0.78 ? "gold" : "crimson",
      note: "Pencapaian detak jantung dibanding target usia (ideal ≥85%)",
    },
    {
      name: "Indeks Beban Segmen ST",
      value: stIsc.toFixed(2),
      tag: stIsc < 1.0 ? "Normal" : stIsc < 2.5 ? "Perhatian" : "Tinggi",
      tone: stIsc < 1.0 ? "emerald" : stIsc < 2.5 ? "gold" : "crimson",
      note: "Gabungan kedalaman & kemiringan segmen ST pada EKG",
    },
    {
      name: "Beban Kerja Otot Jantung",
      value: rpp.toFixed(1),
      tag: rpp >= 12 && rpp <= 24 ? "Wajar" : "Perhatian",
      tone: rpp >= 12 && rpp <= 24 ? "emerald" : "gold",
      note: "Rate Pressure Product (tensi × detak jantung / 1000)",
    },
  ] as const;

  const zoneStyles = {
    safe: {
      banner: "bg-[#ECFDF5] border-[#A7F3D0]",
      pill: "bg-[#D1FAE5] text-[#065F46] border-[#A7F3D0]",
      heading: "text-[#059669]",
    },
    warn: {
      banner: "bg-[#FFFBEB] border-[#F4DFA2]",
      pill: "bg-[#FEF6E0] text-[#9A6F05] border-[#F4DFA2]",
      heading: "text-[#B45309]",
    },
    high: {
      banner: "bg-[#FEF2F2] border-[#FECACA]",
      pill: "bg-[#FEE2E2] text-[#991B1B] border-[#FECACA]",
      heading: "text-[#DC2626]",
    },
  };

  return (
    <div className="space-y-4">
      {/* Compact Header + Inline Preset Bar (saves vertical space above the fold) */}
      <MotionFadeIn className="flex flex-col xl:flex-row xl:items-end justify-between gap-3">
        <div>
          <h1 className="font-display text-2xl sm:text-[1.85rem] font-bold tracking-tight text-[#0F172A]">
            Cek Risiko Penyakit Jantung
          </h1>
          <p className="text-xs sm:text-sm text-[#475569] mt-0.5">
            Atur parameter di kiri untuk melihat estimasi risiko &amp; rekomendasi dokter secara{" "}
            <em>real-time</em>.
          </p>
        </div>

        {/* Inline Preset Strip */}
        <div className="flex flex-col sm:flex-row sm:items-center gap-2">
          <span className="text-[10.5px] font-bold uppercase tracking-wider text-[#64748B] shrink-0">
            Contoh:
          </span>
          <div className="grid grid-cols-2 sm:flex sm:flex-wrap gap-1.5">
            {PRESETS.map((p) => {
              const isSelected = activePresetId === p.id;
              return (
                <motion.button
                  key={p.id}
                  type="button"
                  whileHover={{ y: -1 }}
                  whileTap={{ scale: 0.97 }}
                  onClick={() => applyPreset(p.id)}
                  title={p.desc}
                  className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1.5 text-[11.5px] font-semibold transition-all cursor-pointer ${
                    isSelected
                      ? "border-[#1976D2] bg-[#EFF6FF] text-[#0D47A1] shadow-xs"
                      : "border-[#E2E8F0] bg-white hover:border-[#1976D2]/60 text-[#334155]"
                  }`}
                >
                  <span
                    className="w-2 h-2 rounded-full shrink-0"
                    style={{ backgroundColor: p.dotColor }}
                  />
                  <span className="truncate">{p.badge}</span>
                </motion.button>
              );
            })}
          </div>
        </div>
      </MotionFadeIn>

      {/* Mobile Sticky Live Risk Pill */}
      {prediction && !apiError && (
        <motion.div
          initial={{ opacity: 0, y: -8 }}
          animate={{ opacity: 1, y: 0 }}
          className={`lg:hidden sticky top-[68px] z-30 rounded-2xl border px-3.5 py-2.5 shadow-[0_8px_22px_rgba(15,23,42,0.08)] backdrop-blur-md flex items-center justify-between gap-2 ${zoneStyles[prediction.zone].banner}`}
        >
          <div className="min-w-0">
            <div className="text-[10px] font-bold uppercase tracking-wider text-[#475569]">
              Estimasi Risiko Real-Time
            </div>
            <div className="flex items-baseline gap-2">
              <span
                className={`font-mono text-lg font-extrabold tabular-nums ${zoneStyles[prediction.zone].heading}`}
              >
                {(prediction.prob_sakit * 100).toFixed(1)}%
              </span>
              <span className="text-xs font-semibold text-[#0F172A] truncate">
                {prediction.label === 1 ? "Perlu Konfirmasi" : "Risiko Rendah"}
              </span>
            </div>
          </div>
          <a
            href="#hasil-evaluasi"
            className="shrink-0 rounded-full bg-[#0F172A] hover:bg-[#1976D2] text-white px-3.5 py-1.5 text-xs font-semibold transition-colors"
          >
            Lihat Hasil ↓
          </a>
        </motion.div>
      )}

      {/* MAIN 5 / 7 CLINICAL WORKSPACE (Left: Unified Input Console | Right: Sticky Live Dashboard) */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
        {/* LEFT COLUMN (5 cols): UNIFIED COMPACT INPUT CONSOLE */}
        <MotionFadeIn delay={0.05} className="lg:col-span-5 space-y-3">
          {/* Mode Switcher */}
          <div className="isolate grid grid-cols-2 gap-1 bg-[#F1F5F9]/90 border border-[#E2E8F0] rounded-full p-1 shadow-[inset_0_1px_2px_rgba(15,23,42,0.04)]">
            {[
              { id: "basic" as const, label: "Pemeriksaan Dasar", shortLabel: "Dasar", icon: Stethoscope },
              { id: "full" as const, label: "Surat Lab & EKG", shortLabel: "Lab & EKG", icon: FileText },
            ].map(({ id, label, shortLabel, icon: Icon }) => {
              const active = inputMode === id;
              return (
                <button
                  key={id}
                  type="button"
                  onClick={() => setInputMode(id)}
                  className={`relative inline-flex items-center justify-center rounded-full py-2 px-2.5 text-xs font-semibold transition-colors cursor-pointer focus:outline-none focus-visible:ring-2 focus-visible:ring-[#1976D2]/40 ${
                    active ? "text-white" : "text-[#475569] hover:text-[#0F172A]"
                  }`}
                >
                  {active && (
                    <motion.span
                      layoutId="inputModePill"
                      transition={{ type: "spring", stiffness: 420, damping: 34 }}
                      className="absolute inset-0 rounded-full bg-gradient-to-r from-[#1565C0] via-[#1976D2] to-[#2196F3] shadow-[0_3px_10px_rgba(25,118,210,0.3)] z-0"
                    />
                  )}
                  <span className="relative z-10 inline-flex items-center gap-1.5">
                    <Icon className="w-3.5 h-3.5 shrink-0" />
                    <span className="sm:hidden">{shortLabel}</span>
                    <span className="hidden sm:inline">{label}</span>
                  </span>
                </button>
              );
            })}
          </div>

          {/* Unified Clean Input Card (replaces 3 fragmented heavy cards!) */}
          <div className="bg-white border border-[#E2E8F0] rounded-2xl shadow-[0_6px_20px_rgba(15,23,42,0.04)] divide-y divide-[#F1F5F9]">
            {/* Part 1: Data Diri & Keluhan Dada */}
            <div className="p-4 space-y-3.5">
              <div className="text-[10.5px] font-bold tracking-wider uppercase text-[#1976D2]">
                1 · Data Diri &amp; Keluhan Dada
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3.5 items-end">
                <div>
                  <div className="flex justify-between items-center text-xs font-semibold mb-1.5">
                    <label htmlFor="age">Usia</label>
                    <span className="font-mono text-[#1976D2] bg-[#EFF6FF] border border-[#BFDBFE] px-2 py-0.5 rounded-full text-[11px] font-bold">
                      {patient.age} thn
                    </span>
                  </div>
                  <input
                    id="age"
                    type="range"
                    min={20}
                    max={90}
                    value={patient.age}
                    onChange={(e) => updateField("age", Number(e.target.value))}
                    className="cardio-range"
                  />
                </div>

                <div>
                  <span className="block text-xs font-semibold mb-1.5">Jenis Kelamin</span>
                  <div className="grid grid-cols-2 gap-1 bg-[#F1F5F9] border border-[#E2E8F0] rounded-xl p-0.5">
                    {[
                      { val: 1, label: "Laki-laki" },
                      { val: 0, label: "Perempuan" },
                    ].map((opt) => (
                      <button
                        key={opt.val}
                        type="button"
                        onClick={() => updateField("sex", opt.val)}
                        className={`rounded-lg py-1.5 text-xs font-semibold transition-all cursor-pointer ${
                          patient.sex === opt.val
                            ? "bg-white text-[#0D47A1] shadow-xs border border-[#BFDBFE]"
                            : "text-[#475569] hover:text-[#0F172A]"
                        }`}
                      >
                        {opt.label}
                      </button>
                    ))}
                  </div>
                </div>
              </div>

              <div>
                <label htmlFor="cp" className="block text-xs font-semibold mb-1.5">
                  {inputMode === "basic" ? "Keluhan Area Dada" : "Tipe Nyeri Dada"}
                </label>
                <div className="relative">
                  <select
                    id="cp"
                    value={patient.chest_pain_type}
                    onChange={(e) => updateField("chest_pain_type", Number(e.target.value))}
                    className="w-full appearance-none rounded-xl border border-[#E2E8F0] bg-[#F8FAFC] hover:border-[#1976D2]/60 pl-3 pr-8 py-2 text-xs font-medium text-[#0F172A] focus:outline-none focus:border-[#1976D2] focus:bg-white transition-colors"
                  >
                    {inputMode === "basic"
                      ? [2, 3, 1, 4].map((code) => (
                          <option key={code} value={code}>
                            {CP_PATIENT_LABELS[code]}
                          </option>
                        ))
                      : [1, 2, 3, 4].map((code) => (
                          <option key={code} value={code}>
                            {CP_DOCTOR_LABELS[code]}
                          </option>
                        ))}
                  </select>
                  <ChevronDown className="w-4 h-4 text-[#64748B] pointer-events-none absolute right-2.5 top-1/2 -translate-y-1/2" />
                </div>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                <div>
                  <span className="block text-xs font-semibold mb-1.5">Nyeri Saat Aktivitas</span>
                  <div className="grid grid-cols-2 gap-1 bg-[#F1F5F9] border border-[#E2E8F0] rounded-xl p-0.5">
                    {[
                      { val: 0, label: "Tidak" },
                      { val: 1, label: "Ya" },
                    ].map((opt) => (
                      <button
                        key={opt.val}
                        type="button"
                        onClick={() => updateField("exercise_angina", opt.val)}
                        className={`rounded-lg py-1.5 text-xs font-semibold transition-all cursor-pointer ${
                          patient.exercise_angina === opt.val
                            ? "bg-white text-[#0D47A1] shadow-xs border border-[#BFDBFE]"
                            : "text-[#475569] hover:text-[#0F172A]"
                        }`}
                      >
                        {opt.label}
                      </button>
                    ))}
                  </div>
                </div>

                <div>
                  <span className="block text-xs font-semibold mb-1.5">Gula Darah Puasa</span>
                  <div className="grid grid-cols-2 gap-1 bg-[#F1F5F9] border border-[#E2E8F0] rounded-xl p-0.5">
                    {[
                      { val: 0, label: "≤ 120" },
                      { val: 1, label: "> 120" },
                    ].map((opt) => (
                      <button
                        key={opt.val}
                        type="button"
                        onClick={() => updateField("fasting_blood_sugar", opt.val)}
                        className={`rounded-lg py-1.5 text-xs font-semibold transition-all cursor-pointer ${
                          patient.fasting_blood_sugar === opt.val
                            ? "bg-white text-[#0D47A1] shadow-xs border border-[#BFDBFE]"
                            : "text-[#475569] hover:text-[#0F172A]"
                        }`}
                      >
                        {opt.label}
                      </button>
                    ))}
                  </div>
                </div>
              </div>
            </div>

            {/* Part 2: Tekanan Darah, Kolesterol & Detak Jantung */}
            <div className="p-4 space-y-3.5">
              <div className="text-[10.5px] font-bold tracking-wider uppercase text-[#1976D2]">
                2 · Tanda Vital &amp; Laboratorium
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3.5">
                <div>
                  <div className="flex justify-between items-center text-xs font-semibold mb-1.5">
                    <label htmlFor="bp">Tensi Sistolik</label>
                    <span className="font-mono text-[#1976D2] font-bold">
                      {patient.resting_bp_s} mmHg
                    </span>
                  </div>
                  <input
                    id="bp"
                    type="range"
                    min={0}
                    max={220}
                    value={patient.resting_bp_s}
                    onChange={(e) => updateField("resting_bp_s", Number(e.target.value))}
                    className="cardio-range"
                  />
                  <VitalBadge kind={bpHint.kind} text={bpHint.text} />
                </div>

                <div>
                  <div className="flex justify-between items-center text-xs font-semibold mb-1.5">
                    <label htmlFor="chol">Kolesterol Total</label>
                    <span className="font-mono text-[#1976D2] font-bold">
                      {patient.cholesterol} mg/dL
                    </span>
                  </div>
                  <input
                    id="chol"
                    type="range"
                    min={0}
                    max={620}
                    value={patient.cholesterol}
                    onChange={(e) => updateField("cholesterol", Number(e.target.value))}
                    className="cardio-range"
                  />
                  <VitalBadge kind={cholHint.kind} text={cholHint.text} />
                </div>
              </div>

              <div>
                <div className="flex justify-between items-center text-xs font-semibold mb-1.5">
                  <label htmlFor="hr">Detak Jantung Maks (Olahraga)</label>
                  <span className="font-mono text-[#1976D2] font-bold">
                    {patient.max_heart_rate} bpm
                  </span>
                </div>
                <input
                  id="hr"
                  type="range"
                  min={60}
                  max={210}
                  value={patient.max_heart_rate}
                  onChange={(e) => updateField("max_heart_rate", Number(e.target.value))}
                  className="cardio-range"
                />
                <VitalBadge kind={hrHint.kind} text={hrHint.text} />
              </div>
            </div>

            {/* Part 3: Rekam Jantung (EKG) */}
            <div className="p-4 space-y-3">
              <div className="text-[10.5px] font-bold tracking-wider uppercase text-[#1976D2]">
                3 · {inputMode === "basic" ? "Catatan Rekam Jantung (EKG)" : "Hasil EKG & Treadmill"}
              </div>

              {inputMode === "basic" ? (
                <div className="space-y-1.5">
                  {[
                    {
                      idx: 0,
                      label: "Belum pernah EKG / EKG normal",
                      apply: { resting_ecg: 0, oldpeak: 0.0, st_slope: 1 },
                    },
                    {
                      idx: 1,
                      label: "Perubahan ringan / gelombang ST mendatar",
                      apply: { resting_ecg: 1, oldpeak: 1.0, st_slope: 2 },
                    },
                    {
                      idx: 2,
                      label: "Penurunan segmen ST cukup jelas pada EKG",
                      apply: { resting_ecg: 1, oldpeak: 2.2, st_slope: 2 },
                    },
                  ].map((opt) => (
                    <button
                      key={opt.idx}
                      type="button"
                      onClick={() => {
                        setPatient((prev) => ({ ...prev, ...opt.apply }));
                        setActivePresetId(null);
                      }}
                      className={`w-full text-left rounded-xl border px-3 py-2 text-xs font-medium transition-all cursor-pointer ${
                        ekgChoice === opt.idx
                          ? "border-[#1976D2] bg-[#EFF6FF] text-[#0D47A1] font-semibold"
                          : "border-[#E2E8F0] bg-[#F8FAFC] text-[#0F172A] hover:border-[#1976D2]/50"
                      }`}
                    >
                      {opt.label}
                    </button>
                  ))}
                </div>
              ) : (
                <div className="space-y-3">
                  <div>
                    <div className="flex justify-between text-xs font-semibold mb-1.5">
                      <label htmlFor="oldpeak">Penurunan ST / Oldpeak</label>
                      <span className="font-mono text-[#1976D2] font-bold">
                        {patient.oldpeak.toFixed(1)} mm
                      </span>
                    </div>
                    <input
                      id="oldpeak"
                      type="range"
                      min={-3.0}
                      max={6.5}
                      step={0.1}
                      value={patient.oldpeak}
                      onChange={(e) => updateField("oldpeak", Number(e.target.value))}
                      className="cardio-range"
                    />
                  </div>

                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                    <div>
                      <label htmlFor="ecg" className="block text-xs font-semibold mb-1">
                        EKG Istirahat
                      </label>
                      <div className="relative">
                        <select
                          id="ecg"
                          value={patient.resting_ecg}
                          onChange={(e) => updateField("resting_ecg", Number(e.target.value))}
                          className="w-full appearance-none rounded-xl border border-[#E2E8F0] bg-[#F8FAFC] hover:border-[#1976D2]/60 pl-3 pr-8 py-2 text-xs font-medium text-[#0F172A] focus:outline-none focus:border-[#1976D2]"
                        >
                          {[0, 1, 2].map((code) => (
                            <option key={code} value={code}>
                              {ECG_LABELS[code]}
                            </option>
                          ))}
                        </select>
                        <ChevronDown className="w-4 h-4 text-[#64748B] pointer-events-none absolute right-2.5 top-1/2 -translate-y-1/2" />
                      </div>
                    </div>

                    <div>
                      <label htmlFor="slope" className="block text-xs font-semibold mb-1">
                        Arah Segmen ST
                      </label>
                      <div className="relative">
                        <select
                          id="slope"
                          value={patient.st_slope}
                          onChange={(e) => updateField("st_slope", Number(e.target.value))}
                          className="w-full appearance-none rounded-xl border border-[#E2E8F0] bg-[#F8FAFC] hover:border-[#1976D2]/60 pl-3 pr-8 py-2 text-xs font-medium text-[#0F172A] focus:outline-none focus:border-[#1976D2]"
                        >
                          {[1, 2, 3].map((code) => (
                            <option key={code} value={code}>
                              {SLOPE_LABELS[code]}
                            </option>
                          ))}
                        </select>
                        <ChevronDown className="w-4 h-4 text-[#64748B] pointer-events-none absolute right-2.5 top-1/2 -translate-y-1/2" />
                      </div>
                    </div>
                  </div>

                  <EkgMonitor
                    oldpeak={patient.oldpeak}
                    stSlope={patient.st_slope}
                    maxHr={patient.max_heart_rate}
                  />
                </div>
              )}
            </div>

            {/* Collapsible Threshold Setting */}
            <div>
              <button
                type="button"
                onClick={() => setShowThreshold((s) => !s)}
                className="w-full flex items-center justify-between px-4 py-3 text-xs font-semibold text-[#475569] hover:text-[#0F172A] cursor-pointer"
              >
                <span className="inline-flex items-center gap-2">
                  <SlidersHorizontal className="w-3.5 h-3.5" />
                  Sensitivitas Skrining Dokter (Ambang: {patient.threshold.toFixed(2)})
                </span>
                {showThreshold ? <ChevronUp className="w-4 h-4" /> : <ChevronDown className="w-4 h-4" />}
              </button>
              <AnimatePresence>
                {showThreshold && (
                  <motion.div
                    initial={{ opacity: 0, height: 0 }}
                    animate={{ opacity: 1, height: "auto" }}
                    exit={{ opacity: 0, height: 0 }}
                    transition={{ duration: 0.22, ease: EASE_SMOOTH }}
                    className="overflow-hidden border-t border-[#F1F5F9]"
                  >
                    <div className="px-4 pb-4 pt-3">
                      <input
                        id="thr"
                        type="range"
                        min={0.25}
                        max={0.65}
                        step={0.05}
                        value={patient.threshold}
                        onChange={(e) => updateField("threshold", Number(e.target.value))}
                        className="cardio-range"
                      />
                      <p className="text-[11px] text-[#64748B] mt-1.5">
                        Default 0,35 meminimalkan kasus penyakit jantung yang terlewat (False Negative).
                      </p>
                    </div>
                  </motion.div>
                )}
              </AnimatePresence>
            </div>
          </div>
        </MotionFadeIn>

        {/* RIGHT COLUMN (7 cols): STICKY LIVE CLINICAL DASHBOARD */}
        <MotionFadeIn
          delay={0.1}
          id="hasil-evaluasi"
          className="lg:col-span-7 lg:sticky lg:top-20 space-y-4 scroll-mt-24"
        >
          {apiError ? (
            <div className="bg-[#FEF2F2] border border-[#FECACA] rounded-2xl p-5 text-sm text-[#991B1B] space-y-2">
              <div className="font-bold flex items-center gap-2">
                <AlertCircle className="w-4 h-4" />
                Terjadi Kesalahan Evaluasi
              </div>
              <p className="text-xs leading-relaxed">{apiError}</p>
              <button
                type="button"
                onClick={() => fetchPrediction(patient)}
                className="inline-flex items-center gap-1.5 rounded-full bg-[#DC2626] text-white px-4 py-1.5 text-xs font-semibold hover:bg-[#B91C1C] cursor-pointer"
              >
                <RefreshCw className="w-3.5 h-3.5" />
                Coba Lagi
              </button>
            </div>
          ) : (
            <>
              {/* HORIZONTAL SPLIT HERO CARD: Gauge (left) + Verdict & Download (right) */}
              <div className="bg-white border border-[#E2E8F0] rounded-2xl p-4 sm:p-5 shadow-[0_8px_26px_rgba(15,23,42,0.05)]">
                {loadingPred && !prediction ? (
                  <div className="h-[190px] flex items-center justify-center text-sm text-[#475569]">
                    Menghitung evaluasi risiko jantung...
                  </div>
                ) : (
                  prediction && (
                    <div className="grid grid-cols-1 md:grid-cols-12 gap-4 items-center">
                      {/* Gauge */}
                      <div className="md:col-span-5 flex justify-center">
                        <RiskGauge
                          probSakit={prediction.prob_sakit}
                          threshold={prediction.threshold}
                        />
                      </div>

                      {/* Verdict + Action */}
                      <div className="md:col-span-7 space-y-3">
                        <motion.div
                          key={prediction.zone}
                          initial={{ opacity: 0.75 }}
                          animate={{ opacity: 1 }}
                          transition={{ duration: 0.2 }}
                          className={`rounded-2xl border p-3.5 sm:p-4 ${zoneStyles[prediction.zone].banner}`}
                        >
                          <span
                            className={`inline-flex items-center px-2.5 py-0.5 rounded-full text-[10.5px] font-bold border mb-1.5 ${zoneStyles[prediction.zone].pill}`}
                          >
                            {prediction.zone_pill}
                          </span>
                          <h2
                            className={`font-display text-lg sm:text-xl font-bold leading-snug ${zoneStyles[prediction.zone].heading}`}
                          >
                            {prediction.zone_heading}
                          </h2>
                          <p className="text-xs sm:text-[13px] text-[#374151] mt-1 leading-relaxed">
                            {prediction.recommendation}
                          </p>
                        </motion.div>

                        <motion.button
                          type="button"
                          whileHover={{ y: -1 }}
                          whileTap={{ scale: 0.985 }}
                          onClick={handleDownloadReport}
                          className="w-full inline-flex items-center justify-center gap-2 rounded-full border border-[#E2E8F0] bg-[#F8FAFC] hover:bg-[#EFF6FF] hover:border-[#1976D2] hover:text-[#0D47A1] px-4 py-2.5 text-xs font-semibold text-[#0F172A] transition-colors cursor-pointer"
                        >
                          <Download className="w-4 h-4" />
                          Unduh Ringkasan HTML untuk Dibawa ke Dokter
                        </motion.button>
                      </div>
                    </div>
                  )
                )}
              </div>

              {/* 4 CLEAN TABPILLGLIDE SUB-TABS (eliminates tall vertical stacking!) */}
              <div className="isolate grid grid-cols-4 gap-1 bg-[#F1F5F9]/90 border border-[#E2E8F0] rounded-full p-1 shadow-[inset_0_1px_2px_rgba(15,23,42,0.04)]">
                {[
                  { id: "impact" as const, label: "Faktor Risiko", shortLabel: "Faktor", icon: BarChart2 },
                  { id: "summary" as const, label: "Ringkasan & Dokter", shortLabel: "Dokter", icon: MessageSquare },
                  { id: "improve" as const, label: "Simulasi", shortLabel: "Simulasi", icon: Sparkles },
                  { id: "detail" as const, label: "Indikator", shortLabel: "Indikator", icon: HeartPulse },
                ].map(({ id, label, shortLabel, icon: Icon }) => {
                  const active = activeSubTab === id;
                  return (
                    <button
                      key={id}
                      type="button"
                      onClick={() => setActiveSubTab(id)}
                      className={`relative inline-flex items-center justify-center rounded-full py-2 px-1.5 sm:px-2 text-[11px] sm:text-xs font-semibold transition-colors cursor-pointer focus:outline-none focus-visible:ring-2 focus-visible:ring-[#1976D2]/40 ${
                        active ? "text-white" : "text-[#475569] hover:text-[#0F172A]"
                      }`}
                    >
                      {active && (
                        <motion.span
                          layoutId="resultSubTabPill"
                          transition={{ type: "spring", stiffness: 430, damping: 34 }}
                          className="absolute inset-0 rounded-full bg-gradient-to-r from-[#0D47A1] via-[#1565C0] to-[#1976D2] shadow-[0_3px_10px_rgba(13,71,161,0.28)] z-0"
                        />
                      )}
                      <span className="relative z-10 inline-flex items-center gap-1.5 min-w-0">
                        <Icon className="w-3.5 h-3.5 shrink-0 hidden md:inline" />
                        <span className="sm:hidden">{shortLabel}</span>
                        <span className="hidden sm:inline truncate">{label}</span>
                      </span>
                    </button>
                  );
                })}
              </div>

              {/* Animated Tab Panels */}
              <AnimatePresence mode="wait">
                {activeSubTab === "impact" && prediction && (
                  <motion.div
                    key="tab-impact"
                    initial={{ opacity: 0, y: 8 }}
                    animate={{ opacity: 1, y: 0 }}
                    exit={{ opacity: 0, y: -6 }}
                    transition={{ duration: 0.22, ease: EASE_SMOOTH }}
                  >
                    <FeatureImpactChart impacts={prediction.impacts} />
                  </motion.div>
                )}

                {activeSubTab === "summary" && prediction && (
                  <motion.div
                    key="tab-summary"
                    initial={{ opacity: 0, y: 8 }}
                    animate={{ opacity: 1, y: 0 }}
                    exit={{ opacity: 0, y: -6 }}
                    transition={{ duration: 0.22, ease: EASE_SMOOTH }}
                    className="grid grid-cols-1 md:grid-cols-2 gap-4"
                  >
                    <div className="bg-white border border-[#E2E8F0] rounded-2xl p-4 sm:p-5 shadow-[0_6px_20px_rgba(15,23,42,0.04)] space-y-2.5">
                      <h3 className="text-[11px] font-bold tracking-wider uppercase text-[#475569]">
                        Ringkasan Kondisi Anda
                      </h3>
                      <div className="space-y-2">
                        {prediction.findings.map((f, idx) => {
                          const style =
                            f.kind === "risk"
                              ? "bg-[#FEF2F2] border-[#FECACA] text-[#7F1D1D]"
                              : f.kind === "warn"
                              ? "bg-[#FFFBEB] border-[#FDE68A] text-[#78350F]"
                              : "bg-[#ECFDF5] border-[#A7F3D0] text-[#065F46]";
                          const Icon =
                            f.kind === "risk"
                              ? AlertCircle
                              : f.kind === "warn"
                              ? AlertTriangle
                              : CheckCircle2;
                          return (
                            <div
                              key={idx}
                              className={`flex items-start gap-2 rounded-xl border p-2.5 text-xs leading-relaxed ${style}`}
                            >
                              <Icon className="w-4 h-4 shrink-0 mt-0.5" />
                              <div>
                                <strong>{f.title}:</strong> {f.detail}
                              </div>
                            </div>
                          );
                        })}
                      </div>
                    </div>

                    <div className="bg-white border border-[#E2E8F0] rounded-2xl p-4 sm:p-5 shadow-[0_6px_20px_rgba(15,23,42,0.04)] space-y-2.5">
                      <h3 className="text-[11px] font-bold tracking-wider uppercase text-[#475569]">
                        Poin Diskusi dengan Dokter
                      </h3>
                      <ul className="space-y-2">
                        {prediction.doctor_points.map((pt, idx) => (
                          <li
                            key={idx}
                            className="flex items-start gap-2 rounded-xl bg-[#F8FAFC] border border-[#E2E8F0] p-2.5 text-xs text-[#0F172A] leading-relaxed"
                          >
                            <MessageSquare className="w-4 h-4 text-[#1976D2] shrink-0 mt-0.5" />
                            <span>{pt}</span>
                          </li>
                        ))}
                      </ul>
                      <p className="text-[11px] text-[#64748B] pt-1">
                        Berfungsi sebagai pendamping konsultasi, bukan pengganti diagnosis medis.
                      </p>
                    </div>
                  </motion.div>
                )}

                {activeSubTab === "improve" && prediction && (
                  <motion.div
                    key="tab-improve"
                    initial={{ opacity: 0, y: 8 }}
                    animate={{ opacity: 1, y: 0 }}
                    exit={{ opacity: 0, y: -6 }}
                    transition={{ duration: 0.22, ease: EASE_SMOOTH }}
                    className="bg-white border border-[#E2E8F0] rounded-2xl p-5 shadow-[0_6px_20px_rgba(15,23,42,0.04)] space-y-4"
                  >
                    <div>
                      <h3 className="text-[11px] font-bold tracking-wider uppercase text-[#475569]">
                        Simulasi Jika Kondisi Kesehatan Diperbaiki
                      </h3>
                      <p className="text-xs text-[#475569] mt-1">
                        Geser target untuk melihat estimasi penurunan risiko bila tensi, kolesterol,
                        dan kebugaran jantung Anda terkendali.
                      </p>
                    </div>

                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                      <div>
                        <div className="flex justify-between text-xs font-semibold mb-1.5">
                          <label htmlFor="sim-bp">Target Tekanan Darah</label>
                          <span className="font-mono text-[#1976D2] font-bold">{simBp} mmHg</span>
                        </div>
                        <input
                          id="sim-bp"
                          type="range"
                          min={90}
                          max={200}
                          value={simBp}
                          onChange={(e) => setSimBp(Number(e.target.value))}
                          className="cardio-range"
                        />
                      </div>

                      <div>
                        <div className="flex justify-between text-xs font-semibold mb-1.5">
                          <label htmlFor="sim-chol">Target Kolesterol Total</label>
                          <span className="font-mono text-[#1976D2] font-bold">{simChol} mg/dL</span>
                        </div>
                        <input
                          id="sim-chol"
                          type="range"
                          min={120}
                          max={400}
                          value={simChol}
                          onChange={(e) => setSimChol(Number(e.target.value))}
                          className="cardio-range"
                        />
                      </div>

                      <div>
                        <div className="flex justify-between text-xs font-semibold mb-1.5">
                          <label htmlFor="sim-hr">Target Detak Jantung</label>
                          <span className="font-mono text-[#1976D2] font-bold">{simHr} bpm</span>
                        </div>
                        <input
                          id="sim-hr"
                          type="range"
                          min={70}
                          max={200}
                          value={simHr}
                          onChange={(e) => setSimHr(Number(e.target.value))}
                          className="cardio-range"
                        />
                      </div>

                      <label className="flex items-start gap-2.5 rounded-xl border border-[#E2E8F0] bg-[#F8FAFC] p-3 text-xs font-medium text-[#0F172A] cursor-pointer">
                        <input
                          type="checkbox"
                          checked={simResolveIschemia}
                          onChange={(e) => setSimResolveIschemia(e.target.checked)}
                          className="mt-0.5 accent-[#1976D2]"
                        />
                        <span>Keluhan aktivitas &amp; segmen ST teratasi lewat terapi dokter</span>
                      </label>
                    </div>

                    {simResult && (
                      <div className="grid grid-cols-3 gap-3 pt-1">
                        <div className="rounded-xl bg-[#F8FAFC] border border-[#E2E8F0] p-3 text-center">
                          <div className="text-[11px] font-semibold text-[#475569]">Saat Ini</div>
                          <div className="font-mono text-xl font-extrabold text-[#0F172A] mt-0.5">
                            {(simResult.base_prob * 100).toFixed(1)}%
                          </div>
                        </div>

                        <div className="rounded-xl bg-[#F8FAFC] border border-[#E2E8F0] p-3 text-center">
                          <div className="text-[11px] font-semibold text-[#475569]">Estimasi Baru</div>
                          <div className="font-mono text-xl font-extrabold text-[#059669] mt-0.5">
                            {(simResult.sim_prob * 100).toFixed(1)}%
                          </div>
                          <div
                            className={`font-mono text-[11px] font-bold mt-0.5 ${
                              simResult.delta_pct <= 0 ? "text-[#059669]" : "text-[#DC2626]"
                            }`}
                          >
                            {simResult.delta_pct > 0
                              ? `+${simResult.delta_pct}%`
                              : `${simResult.delta_pct}%`}
                          </div>
                        </div>

                        <div className="rounded-xl bg-[#F8FAFC] border border-[#E2E8F0] p-3 text-center flex flex-col justify-center">
                          <div className="text-[11px] font-semibold text-[#475569]">Kategori</div>
                          <div
                            className={`text-xs font-bold mt-1 ${
                              simResult.sim_label === 0 ? "text-[#059669]" : "text-[#B45309]"
                            }`}
                          >
                            {simResult.sim_category}
                          </div>
                        </div>
                      </div>
                    )}

                    <motion.button
                      type="button"
                      whileHover={{ scale: 1.01 }}
                      whileTap={{ scale: 0.985 }}
                      onClick={applySimulationToForm}
                      disabled={!simResult}
                      className="w-full rounded-full bg-gradient-to-r from-[#1565C0] to-[#2196F3] text-white py-2.5 px-4 text-xs sm:text-sm font-semibold shadow-sm hover:opacity-95 transition-opacity disabled:opacity-50 cursor-pointer"
                    >
                      Terapkan Target Ini ke Formulir
                    </motion.button>
                  </motion.div>
                )}

                {activeSubTab === "detail" && prediction && (
                  <motion.div
                    key="tab-detail"
                    initial={{ opacity: 0, y: 8 }}
                    animate={{ opacity: 1, y: 0 }}
                    exit={{ opacity: 0, y: -6 }}
                    transition={{ duration: 0.22, ease: EASE_SMOOTH }}
                    className="grid grid-cols-1 xl:grid-cols-12 gap-4 items-center bg-white border border-[#E2E8F0] rounded-2xl p-4 sm:p-5 shadow-[0_6px_20px_rgba(15,23,42,0.04)]"
                  >
                    <div className="xl:col-span-7">
                      <h3 className="text-[11px] font-bold tracking-wider uppercase text-[#475569] mb-1">
                        Radar Perbandingan vs Rata-Rata Pasien
                      </h3>
                      <PatientRadarChart data={prediction.radar} />
                    </div>

                    <div className="xl:col-span-5 grid grid-cols-2 xl:grid-cols-1 gap-2.5">
                      {feCards.map((card) => {
                        const badgeCls =
                          card.tone === "emerald"
                            ? "bg-[#ECFDF5] text-[#065F46] border-[#A7F3D0]"
                            : card.tone === "gold"
                            ? "bg-[#FEF6E0] text-[#9A6F05] border-[#F4DFA2]"
                            : "bg-[#FEF2F2] text-[#991B1B] border-[#FECACA]";
                        return (
                          <div
                            key={card.name}
                            className="rounded-xl border border-[#E2E8F0] bg-[#F8FAFC] p-3"
                          >
                            <div className="flex items-center justify-between gap-2">
                              <span className="text-[11px] font-bold text-[#0F172A]">
                                {card.name}
                              </span>
                              <span
                                className={`text-[10px] font-bold px-2 py-0.5 rounded-full border ${badgeCls}`}
                              >
                                {card.tag}
                              </span>
                            </div>
                            <div className="font-mono text-lg font-extrabold text-[#0F172A] mt-0.5">
                              {card.value}
                            </div>
                            <div className="text-[10.5px] text-[#64748B] mt-0.5 leading-snug">
                              {card.note}
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  </motion.div>
                )}
              </AnimatePresence>
            </>
          )}
        </MotionFadeIn>
      </div>
    </div>
  );
}
