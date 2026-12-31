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
      className={`inline-flex items-center gap-1.5 text-[11px] font-semibold px-2.5 py-0.5 rounded-full border mt-1.5 ${styles}`}
    >
      <span
        className={`w-1.5 h-1.5 rounded-full ${
          kind === "ok" ? "bg-[#059669]" : kind === "warn" ? "bg-[#D97706]" : "bg-[#DC2626]"
        }`}
      />
      {text}
    </span>
  );
}

export default function RiskCheckerPage() {
  const [patient, setPatient] = useState<PatientInput>(DEFAULT_PATIENT);
  const [activePresetId, setActivePresetId] = useState<string | null>("waspada");
  const [presetNotice, setPresetNotice] = useState<{ title: string; desc: string } | null>(null);
  const [inputMode, setInputMode] = useState<"basic" | "full">("basic");
  const [showThreshold, setShowThreshold] = useState(false);
  const [activeSubTab, setActiveSubTab] = useState<"cause" | "improve" | "detail">("cause");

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
    setPresetNotice(null);
  };

  const applyPreset = (presetId: string) => {
    const p = PRESETS.find((item) => item.id === presetId);
    if (!p) return;
    setPatient((prev) => ({ ...p.data, threshold: prev.threshold }));
    setActivePresetId(presetId);
    setPresetNotice({ title: p.title, desc: p.desc });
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
      setApiError(
        "Server ML FastAPI belum berjalan di port 8000. Jalankan backend terlebih dahulu dengan .\\start-dev.ps1 atau uvicorn api.main:app --port 8000."
      );
    } finally {
      setLoadingPred(false);
    }
  }, []);

  useEffect(() => {
    if (debounceRef.current) clearTimeout(debounceRef.current);
    debounceRef.current = setTimeout(() => {
      fetchPrediction(patient);
    }, 140);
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
    }, 140);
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
    setPresetNotice({
      title: "Simulasi Perbaikan",
      desc: "Nilai simulasi perbaikan telah diterapkan ke formulir Anda.",
    });
    setActiveSubTab("cause");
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
    <div className="space-y-5">
      {/* Page Intro */}
      <MotionFadeIn>
        <h1 className="font-display text-2xl sm:text-[2rem] font-bold tracking-tight text-[#0F172A]">
          Cek Risiko Penyakit Jantung Anda
        </h1>
        <p className="text-sm sm:text-[15px] text-[#475569] mt-1 leading-relaxed">
          Masukkan keluhan atau angka hasil pemeriksaan Anda untuk melihat gambaran risiko jantung
          dan menyiapkan poin diskusi bersama dokter.
        </p>
      </MotionFadeIn>

      {/* Quick Presets — Clean 2x2 grid on mobile (zero cut-off), 4-col on desktop */}
      <MotionFadeIn delay={0.05}>
        <section className="bg-white/90 backdrop-blur-xs border border-[#E2E8F0] rounded-2xl p-3.5 sm:p-5 shadow-[0_6px_20px_rgba(15,23,42,0.04)]">
          <div className="flex flex-wrap justify-between items-center gap-1.5 mb-2.5 sm:mb-3">
            <span className="text-[10.5px] sm:text-[11px] font-bold tracking-wider uppercase text-[#475569]">
              Coba Cepat · Contoh Kondisi Pasien
            </span>
            <span className="text-xs text-[#64748B] hidden sm:inline">
              Atau langsung sesuaikan angka Anda pada formulir di bawah
            </span>
          </div>

          <div className="grid grid-cols-2 lg:grid-cols-4 gap-2 sm:gap-2.5 py-0.5">
            {PRESETS.map((p) => {
              const isSelected = activePresetId === p.id;
              return (
                <motion.button
                  key={p.id}
                  type="button"
                  whileHover={{ y: -2 }}
                  whileTap={{ scale: 0.97 }}
                  onClick={() => applyPreset(p.id)}
                  title={p.desc}
                  className={`flex items-center justify-start sm:justify-center gap-2 rounded-xl sm:rounded-full border px-3 sm:px-4 py-2.5 sm:py-2 text-left text-[11.5px] sm:text-[13px] font-semibold transition-all cursor-pointer ${
                    isSelected
                      ? "border-[#1976D2] bg-[#EFF6FF] text-[#0D47A1] shadow-xs"
                      : "border-[#E2E8F0] bg-[#F8FAFC] hover:bg-[#EFF6FF]/60 hover:border-[#1976D2]/60 text-[#0F172A]"
                  }`}
                >
                  <span
                    className="w-2.5 h-2.5 rounded-full shrink-0"
                    style={{ backgroundColor: p.dotColor }}
                  />
                  <span className="leading-tight line-clamp-1">{p.badge}</span>
                </motion.button>
              );
            })}
          </div>

          <AnimatePresence>
            {presetNotice && (
              <motion.p
                initial={{ opacity: 0, height: 0 }}
                animate={{ opacity: 1, height: "auto" }}
                exit={{ opacity: 0, height: 0 }}
                className="text-xs text-[#475569] mt-2.5 overflow-hidden"
              >
                Contoh aktif: <strong className="text-[#0F172A]">{presetNotice.title}</strong> —{" "}
                {presetNotice.desc}
              </motion.p>
            )}
          </AnimatePresence>
        </section>
      </MotionFadeIn>

      {/* Mobile Live Risk Floating Pill */}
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

      {/* Main 2-Column Workspace */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 lg:gap-6 items-start">
        {/* LEFT COLUMN: PATIENT INPUT FORM */}
        <MotionFadeIn delay={0.08} className="lg:col-span-6 lg:sticky lg:top-20 space-y-4">
          {/* Mode Switcher — Responsive TabPillGlide track */}
          <div className="isolate grid grid-cols-2 gap-1 bg-[#F1F5F9]/90 border border-[#E2E8F0] rounded-full p-1 shadow-[inset_0_1px_2px_rgba(15,23,42,0.04)]">
            {[
              { id: "basic" as const, label: "Pemeriksaan Dasar", shortLabel: "Dasar", icon: Stethoscope },
              { id: "full" as const, label: "Surat Lab & EKG Dokter", shortLabel: "Lab & EKG", icon: FileText },
            ].map(({ id, label, shortLabel, icon: Icon }) => {
              const active = inputMode === id;
              return (
                <button
                  key={id}
                  type="button"
                  onClick={() => setInputMode(id)}
                  className={`relative inline-flex items-center justify-center rounded-full py-2 px-2.5 sm:px-3 text-xs sm:text-[13px] font-semibold transition-colors cursor-pointer focus:outline-none focus-visible:ring-2 focus-visible:ring-[#1976D2]/40 ${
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
                  <span className="relative z-10 inline-flex items-center gap-1.5 sm:gap-2">
                    <Icon className="w-3.5 h-3.5 shrink-0" />
                    <span className="sm:hidden">{shortLabel}</span>
                    <span className="hidden sm:inline">{label}</span>
                  </span>
                </button>
              );
            })}
          </div>

          {/* Section 1 */}
          <div className="bg-white border border-[#E2E8F0] rounded-2xl p-4 sm:p-5 shadow-[0_6px_20px_rgba(15,23,42,0.04)] space-y-4">
            <div className="text-[11px] font-bold tracking-wider uppercase text-[#475569]">
              1 · Data Diri &amp; Keluhan Dada
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 items-end">
              <div>
                <div className="flex justify-between items-center text-xs font-semibold mb-2">
                  <label htmlFor="age">Usia Anda</label>
                  <span className="font-mono text-[#1976D2] bg-[#EFF6FF] border border-[#BFDBFE] px-2 py-0.5 rounded-full font-bold">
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
                <div className="grid grid-cols-2 gap-1.5 bg-[#F1F5F9] border border-[#E2E8F0] rounded-xl p-1">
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
                {inputMode === "basic"
                  ? "Keluhan yang Dirasakan di Area Dada"
                  : "Tipe Keluhan Nyeri Dada"}
              </label>
              <div className="relative">
                <select
                  id="cp"
                  value={patient.chest_pain_type}
                  onChange={(e) => updateField("chest_pain_type", Number(e.target.value))}
                  className="w-full appearance-none rounded-xl border border-[#E2E8F0] bg-[#F8FAFC] hover:border-[#1976D2]/60 pl-3.5 pr-9 py-2.5 text-xs sm:text-sm font-medium text-[#0F172A] focus:outline-none focus:border-[#1976D2] focus:bg-white transition-colors"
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
                <ChevronDown className="w-4 h-4 text-[#64748B] pointer-events-none absolute right-3 top-1/2 -translate-y-1/2" />
              </div>
            </div>

            <div>
              <span className="block text-xs font-semibold mb-2">
                {inputMode === "basic"
                  ? "Apakah dada terasa nyeri atau sesak berat saat olahraga / naik tangga?"
                  : "Nyeri Dada Saat Uji Beban / Olahraga"}
              </span>
              <div className="grid grid-cols-2 gap-2.5">
                {[
                  { val: 0, label: inputMode === "basic" ? "Tidak" : "Tidak Ada" },
                  {
                    val: 1,
                    label: inputMode === "basic" ? "Ya, saat beraktivitas" : "Ya / Positif",
                  },
                ].map((opt) => (
                  <button
                    key={opt.val}
                    type="button"
                    onClick={() => updateField("exercise_angina", opt.val)}
                    className={`rounded-xl border px-3 py-2 text-xs font-semibold transition-all cursor-pointer ${
                      patient.exercise_angina === opt.val
                        ? "border-[#1976D2] bg-[#EFF6FF] text-[#0F172A]"
                        : "border-[#E2E8F0] bg-[#F8FAFC] text-[#475569] hover:border-[#1976D2]/50"
                    }`}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>
            </div>
          </div>

          {/* Section 2 */}
          <div className="bg-white border border-[#E2E8F0] rounded-2xl p-5 shadow-[0_6px_20px_rgba(15,23,42,0.04)] space-y-4">
            <div className="text-[11px] font-bold tracking-wider uppercase text-[#475569]">
              2 · Tekanan Darah, Kolesterol &amp; Gula Darah
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
              <div>
                <div className="flex justify-between text-xs font-semibold mb-1.5">
                  <label htmlFor="bp">Tekanan Darah Sistolik</label>
                  <span className="text-[#1976D2] font-bold">{patient.resting_bp_s} mmHg</span>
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
                <div className="flex justify-between text-xs font-semibold mb-1.5">
                  <label htmlFor="chol">Kolesterol Total</label>
                  <span className="text-[#1976D2] font-bold">{patient.cholesterol} mg/dL</span>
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

            {inputMode === "basic" && (
              <div>
                <div className="flex justify-between text-xs font-semibold mb-1.5">
                  <label htmlFor="hr-basic">Detak Jantung Saat Olahraga / Aktivitas Cepat</label>
                  <span className="text-[#1976D2] font-bold">{patient.max_heart_rate} bpm</span>
                </div>
                <input
                  id="hr-basic"
                  type="range"
                  min={60}
                  max={210}
                  value={patient.max_heart_rate}
                  onChange={(e) => updateField("max_heart_rate", Number(e.target.value))}
                  className="cardio-range"
                />
                <VitalBadge kind={hrHint.kind} text={hrHint.text} />
              </div>
            )}

            <div>
              <span className="block text-xs font-semibold mb-2">Gula Darah Puasa</span>
              <div className="grid grid-cols-2 gap-2.5">
                {[
                  { val: 0, label: "Normal (≤ 120 mg/dL)" },
                  { val: 1, label: "Tinggi (> 120 mg/dL)" },
                ].map((opt) => (
                  <button
                    key={opt.val}
                    type="button"
                    onClick={() => updateField("fasting_blood_sugar", opt.val)}
                    className={`rounded-xl border px-3 py-2 text-xs font-semibold transition-all cursor-pointer ${
                      patient.fasting_blood_sugar === opt.val
                        ? "border-[#1976D2] bg-[#EFF6FF] text-[#0F172A]"
                        : "border-[#E2E8F0] bg-[#F8FAFC] text-[#475569] hover:border-[#1976D2]/50"
                    }`}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>
            </div>
          </div>

          {/* Section 3 */}
          <div className="bg-white border border-[#E2E8F0] rounded-2xl p-5 shadow-[0_6px_20px_rgba(15,23,42,0.04)] space-y-4">
            <div className="text-[11px] font-bold tracking-wider uppercase text-[#475569]">
              3 ·{" "}
              {inputMode === "basic"
                ? "Catatan Rekam Jantung (EKG)"
                : "Hasil Rekam Jantung (EKG & Treadmill)"}
            </div>

            {inputMode === "basic" ? (
              <div className="space-y-2">
                {[
                  {
                    idx: 0,
                    label: "Belum pernah EKG / Dokter menyatakan EKG normal",
                    apply: { resting_ecg: 0, oldpeak: 0.0, st_slope: 1 },
                  },
                  {
                    idx: 1,
                    label: "Dokter menyebut ada perubahan ringan / gelombang mendatar",
                    apply: { resting_ecg: 1, oldpeak: 1.0, st_slope: 2 },
                  },
                  {
                    idx: 2,
                    label: "Dokter menyebut ada penurunan segmen ST cukup jelas pada EKG",
                    apply: { resting_ecg: 1, oldpeak: 2.2, st_slope: 2 },
                  },
                ].map((opt) => (
                  <button
                    key={opt.idx}
                    type="button"
                    onClick={() => {
                      setPatient((prev) => ({ ...prev, ...opt.apply }));
                      setPresetNotice(null);
                    }}
                    className={`w-full text-left rounded-xl border px-3.5 py-2.5 text-xs sm:text-[13px] font-medium transition-all cursor-pointer ${
                      ekgChoice === opt.idx
                        ? "border-[#1976D2] bg-[#EFF6FF] text-[#0F172A] font-semibold"
                        : "border-[#E2E8F0] bg-[#F8FAFC] text-[#0F172A] hover:border-[#1976D2]/50"
                    }`}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>
            ) : (
              <div className="space-y-4">
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                  <div>
                    <div className="flex justify-between text-xs font-semibold mb-1.5">
                      <label htmlFor="hr-full">Detak Jantung Maks</label>
                      <span className="text-[#1976D2] font-bold">{patient.max_heart_rate} bpm</span>
                    </div>
                    <input
                      id="hr-full"
                      type="range"
                      min={60}
                      max={210}
                      value={patient.max_heart_rate}
                      onChange={(e) => updateField("max_heart_rate", Number(e.target.value))}
                      className="cardio-range"
                    />
                    <VitalBadge kind={hrHint.kind} text={hrHint.text} />
                  </div>

                  <div>
                    <div className="flex justify-between text-xs font-semibold mb-1.5">
                      <label htmlFor="oldpeak">Penurunan ST / Oldpeak</label>
                      <span className="text-[#1976D2] font-bold">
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
                </div>

                <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                  <div>
                    <label htmlFor="ecg" className="block text-xs font-semibold mb-1.5">
                      Hasil EKG Istirahat
                    </label>
                    <div className="relative">
                      <select
                        id="ecg"
                        value={patient.resting_ecg}
                        onChange={(e) => updateField("resting_ecg", Number(e.target.value))}
                        className="w-full appearance-none rounded-xl border border-[#E2E8F0] bg-[#F8FAFC] hover:border-[#1976D2]/60 pl-3.5 pr-9 py-2.5 text-xs sm:text-sm font-medium text-[#0F172A] focus:outline-none focus:border-[#1976D2] focus:bg-white transition-colors"
                      >
                        {[0, 1, 2].map((code) => (
                          <option key={code} value={code}>
                            {ECG_LABELS[code]}
                          </option>
                        ))}
                      </select>
                      <ChevronDown className="w-4 h-4 text-[#64748B] pointer-events-none absolute right-3 top-1/2 -translate-y-1/2" />
                    </div>
                  </div>

                  <div>
                    <label htmlFor="slope" className="block text-xs font-semibold mb-1.5">
                      Arah Segmen ST Saat Latihan
                    </label>
                    <div className="relative">
                      <select
                        id="slope"
                        value={patient.st_slope}
                        onChange={(e) => updateField("st_slope", Number(e.target.value))}
                        className="w-full appearance-none rounded-xl border border-[#E2E8F0] bg-[#F8FAFC] hover:border-[#1976D2]/60 pl-3.5 pr-9 py-2.5 text-xs sm:text-sm font-medium text-[#0F172A] focus:outline-none focus:border-[#1976D2] focus:bg-white transition-colors"
                      >
                        {[1, 2, 3].map((code) => (
                          <option key={code} value={code}>
                            {SLOPE_LABELS[code]}
                          </option>
                        ))}
                      </select>
                      <ChevronDown className="w-4 h-4 text-[#64748B] pointer-events-none absolute right-3 top-1/2 -translate-y-1/2" />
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
          <div className="bg-white border border-[#E2E8F0] rounded-2xl overflow-hidden shadow-[0_4px_14px_rgba(15,23,42,0.03)]">
            <button
              type="button"
              onClick={() => setShowThreshold((s) => !s)}
              className="w-full flex items-center justify-between px-5 py-3.5 text-xs font-semibold text-[#475569] hover:text-[#0F172A] cursor-pointer"
            >
              <span className="inline-flex items-center gap-2">
                <SlidersHorizontal className="w-3.5 h-3.5" />
                Pengaturan Sensitivitas Skrining (Opsional untuk Dokter)
              </span>
              {showThreshold ? <ChevronUp className="w-4 h-4" /> : <ChevronDown className="w-4 h-4" />}
            </button>
            <AnimatePresence>
              {showThreshold && (
                <motion.div
                  initial={{ opacity: 0, height: 0 }}
                  animate={{ opacity: 1, height: "auto" }}
                  exit={{ opacity: 0, height: 0 }}
                  transition={{ duration: 0.24, ease: EASE_SMOOTH }}
                  className="overflow-hidden border-t border-[#EFF6FF]"
                >
                  <div className="px-5 pb-4 pt-3">
                    <div className="flex justify-between text-xs font-semibold mb-1.5">
                      <label htmlFor="thr">Batas Sensitivitas Deteksi (Default 0,35)</label>
                      <span className="text-[#1976D2] font-bold">
                        {patient.threshold.toFixed(2)}
                      </span>
                    </div>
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
                    <p className="text-[11px] text-[#475569] mt-1.5">
                      Nilai lebih rendah membuat sistem lebih sensitif mendeteksi gejala dini
                      (meminimalkan kasus terlewat).
                    </p>
                  </div>
                </motion.div>
              )}
            </AnimatePresence>
          </div>
        </MotionFadeIn>

        {/* RIGHT COLUMN: LIVE PREDICTION & DOCTOR COMPANION */}
        <MotionFadeIn
          delay={0.12}
          id="hasil-evaluasi"
          className="lg:col-span-6 space-y-4 scroll-mt-24"
        >
          {apiError ? (
            <div className="bg-[#FFF5F5] border border-[#F8CACA] rounded-2xl p-5 text-sm text-[#991B1B] space-y-2">
              <div className="font-bold flex items-center gap-2">
                <AlertCircle className="w-4 h-4" />
                Koneksi ke Backend ML Terputus
              </div>
              <p className="text-xs leading-relaxed">{apiError}</p>
              <button
                type="button"
                onClick={() => fetchPrediction(patient)}
                className="inline-flex items-center gap-1.5 rounded-full bg-[#DC2626] text-white px-4 py-1.5 text-xs font-semibold hover:bg-[#B91C1C] cursor-pointer"
              >
                <RefreshCw className="w-3.5 h-3.5" />
                Coba Hubungkan Ulang
              </button>
            </div>
          ) : (
            <>
              {/* Verdict + Risk Gauge Card */}
              <div className="bg-white border border-[#E2E8F0] rounded-2xl p-5 shadow-[0_6px_20px_rgba(15,23,42,0.04)] space-y-3">
                {loadingPred && !prediction ? (
                  <div className="h-[290px] flex items-center justify-center text-sm text-[#475569]">
                    Menghitung evaluasi risiko jantung...
                  </div>
                ) : (
                  prediction && (
                    <>
                      <motion.div
                        key={prediction.zone}
                        initial={{ opacity: 0.7, scale: 0.99 }}
                        animate={{ opacity: 1, scale: 1 }}
                        transition={{ duration: 0.25 }}
                        className={`rounded-2xl border p-4 ${zoneStyles[prediction.zone].banner}`}
                      >
                        <div className="flex flex-wrap justify-between items-center gap-2 mb-1.5">
                          <span
                            className={`inline-flex items-center px-3 py-0.5 rounded-full text-[11px] font-bold border ${zoneStyles[prediction.zone].pill}`}
                          >
                            {prediction.zone_pill}
                          </span>
                          <span className="text-[11px] font-semibold text-[#475569]">
                            Pendamping Konsultasi Dokter
                          </span>
                        </div>
                        <h2
                          className={`font-display text-xl font-bold ${zoneStyles[prediction.zone].heading}`}
                        >
                          {prediction.zone_heading}
                        </h2>
                        <p className="text-[13px] text-[#374151] mt-1 leading-relaxed">
                          {prediction.recommendation}
                        </p>
                      </motion.div>

                      <RiskGauge
                        probSakit={prediction.prob_sakit}
                        threshold={prediction.threshold}
                      />

                      <motion.button
                        type="button"
                        whileHover={{ y: -1 }}
                        whileTap={{ scale: 0.985 }}
                        onClick={handleDownloadReport}
                        className="w-full inline-flex items-center justify-center gap-2 rounded-full border border-[#E2E8F0] bg-[#F8FAFC] hover:bg-[#EFF6FF] hover:border-[#1976D2] hover:text-[#0F172A] px-4 py-2.5 text-xs sm:text-sm font-semibold text-[#0F172A] transition-colors cursor-pointer"
                      >
                        <Download className="w-4 h-4" />
                        Unduh Ringkasan Pemeriksaan untuk Dibawa ke Dokter
                      </motion.button>
                    </>
                  )
                )}
              </div>

              {/* 3 Patient-Focused Sub-Tabs with TabPillGlide */}
              <div className="isolate grid grid-cols-3 gap-1 bg-[#F1F5F9]/90 border border-[#E2E8F0] rounded-full p-1 shadow-[inset_0_1px_2px_rgba(15,23,42,0.04)]">
                {[
                  { id: "cause" as const, label: "Penyebab & Dokter", shortLabel: "Penyebab", icon: MessageSquare },
                  { id: "improve" as const, label: "Simulasi Perbaikan", shortLabel: "Simulasi", icon: Sparkles },
                  { id: "detail" as const, label: "Indikator Jantung", shortLabel: "Indikator", icon: HeartPulse },
                ].map(({ id, label, shortLabel, icon: Icon }) => {
                  const active = activeSubTab === id;
                  return (
                    <button
                      key={id}
                      type="button"
                      onClick={() => setActiveSubTab(id)}
                      className={`relative inline-flex items-center justify-center rounded-full py-2 px-2 text-xs font-semibold transition-colors cursor-pointer focus:outline-none focus-visible:ring-2 focus-visible:ring-[#1976D2]/40 ${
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
                        <Icon className="w-3.5 h-3.5 shrink-0 hidden sm:inline" />
                        <span className="sm:hidden">{shortLabel}</span>
                        <span className="hidden sm:inline truncate">{label}</span>
                      </span>
                    </button>
                  );
                })}
              </div>

              {/* Animated Sub-Tab Content */}
              <AnimatePresence mode="wait">
                {activeSubTab === "cause" && prediction && (
                  <motion.div
                    key="tab-cause"
                    initial={{ opacity: 0, y: 10 }}
                    animate={{ opacity: 1, y: 0 }}
                    exit={{ opacity: 0, y: -6 }}
                    transition={{ duration: 0.25, ease: EASE_SMOOTH }}
                    className="space-y-4"
                  >
                    <FeatureImpactChart impacts={prediction.impacts} />

                    <div className="bg-white border border-[#E2E8F0] rounded-2xl p-5 shadow-[0_6px_20px_rgba(15,23,42,0.04)] space-y-2.5">
                      <h3 className="text-[11px] font-bold tracking-wider uppercase text-[#475569]">
                        Ringkasan Kondisi Anda
                      </h3>
                      <div className="space-y-2">
                        {prediction.findings.map((f, idx) => {
                          const style =
                            f.kind === "risk"
                              ? "bg-[#FFF5F5] border-[#F8CACA] text-[#7F1D1D]"
                              : f.kind === "warn"
                              ? "bg-[#FFFBEB] border-[#F4DFA2] text-[#78350F]"
                              : "bg-[#EFF6FF] border-[#BFDBFE] text-[#0F172A]";
                          const Icon =
                            f.kind === "risk"
                              ? AlertCircle
                              : f.kind === "warn"
                              ? AlertTriangle
                              : CheckCircle2;
                          return (
                            <div
                              key={idx}
                              className={`flex items-start gap-2.5 rounded-xl border p-3 text-xs sm:text-[13px] leading-relaxed ${style}`}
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

                    <div className="bg-white border border-[#E2E8F0] rounded-2xl p-5 shadow-[0_6px_20px_rgba(15,23,42,0.04)] space-y-2.5">
                      <h3 className="text-[11px] font-bold tracking-wider uppercase text-[#475569]">
                        Hal yang Dapat Anda Diskusikan dengan Dokter
                      </h3>
                      <ul className="space-y-2">
                        {prediction.doctor_points.map((pt, idx) => (
                          <li
                            key={idx}
                            className="flex items-start gap-2.5 rounded-xl bg-[#F8FAFC] border border-[#F1F5F9] p-3 text-xs sm:text-[13px] text-[#0F172A] leading-relaxed"
                          >
                            <MessageSquare className="w-4 h-4 text-[#1976D2] shrink-0 mt-0.5" />
                            <span>{pt}</span>
                          </li>
                        ))}
                      </ul>
                      <p className="text-[11px] text-[#6B7280] pt-1">
                        Alat ini membantu Anda memahami faktor risiko sebagai pendamping, bukan
                        pengganti vonis medis dokter.
                      </p>
                    </div>
                  </motion.div>
                )}

                {activeSubTab === "improve" && prediction && (
                  <motion.div
                    key="tab-improve"
                    initial={{ opacity: 0, y: 10 }}
                    animate={{ opacity: 1, y: 0 }}
                    exit={{ opacity: 0, y: -6 }}
                    transition={{ duration: 0.25, ease: EASE_SMOOTH }}
                    className="bg-white border border-[#E2E8F0] rounded-2xl p-5 shadow-[0_6px_20px_rgba(15,23,42,0.04)] space-y-4"
                  >
                    <div>
                      <h3 className="text-[11px] font-bold tracking-wider uppercase text-[#475569]">
                        Simulasi Jika Kondisi Kesehatan Diperbaiki
                      </h3>
                      <p className="text-xs text-[#475569] mt-1">
                        Geser target di bawah untuk melihat estimasi penurunan risiko apabila
                        tekanan darah, kolesterol, dan kebugaran jantung Anda terkontrol.
                      </p>
                    </div>

                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                      <div>
                        <div className="flex justify-between text-xs font-semibold mb-1.5">
                          <label htmlFor="sim-bp">Target Tekanan Darah</label>
                          <span className="text-[#1976D2] font-bold">{simBp} mmHg</span>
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
                          <span className="text-[#1976D2] font-bold">{simChol} mg/dL</span>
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
                          <label htmlFor="sim-hr">Target Detak Jantung Olahraga</label>
                          <span className="text-[#1976D2] font-bold">{simHr} bpm</span>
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
                        <span>
                          Keluhan sesak/nyeri aktivitas &amp; segmen ST teratasi lewat terapi dokter
                        </span>
                      </label>
                    </div>

                    {simResult && (
                      <div className="grid grid-cols-3 gap-3 pt-2">
                        <div className="rounded-xl bg-[#F8FAFC] border border-[#E2E8F0] p-3.5 text-center">
                          <div className="text-[11px] font-semibold text-[#475569]">
                            Risiko Saat Ini
                          </div>
                          <div className="text-xl font-extrabold text-[#0F172A] mt-0.5">
                            {(simResult.base_prob * 100).toFixed(1)}%
                          </div>
                        </div>

                        <div className="rounded-xl bg-[#F8FAFC] border border-[#E2E8F0] p-3.5 text-center">
                          <div className="text-[11px] font-semibold text-[#475569]">
                            Estimasi Baru
                          </div>
                          <div className="text-xl font-extrabold text-[#1976D2] mt-0.5">
                            {(simResult.sim_prob * 100).toFixed(1)}%
                          </div>
                          <div
                            className={`text-[11px] font-bold mt-0.5 ${
                              simResult.delta_pct <= 0 ? "text-[#1976D2]" : "text-[#DC2626]"
                            }`}
                          >
                            {simResult.delta_pct > 0
                              ? `+${simResult.delta_pct}%`
                              : `${simResult.delta_pct}%`}
                          </div>
                        </div>

                        <div className="rounded-xl bg-[#F8FAFC] border border-[#E2E8F0] p-3.5 text-center flex flex-col justify-center">
                          <div className="text-[11px] font-semibold text-[#475569]">
                            Kategori Baru
                          </div>
                          <div
                            className={`text-xs font-bold mt-1 ${
                              simResult.sim_label === 0 ? "text-[#1976D2]" : "text-[#B45309]"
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
                      className="w-full rounded-full bg-gradient-to-r from-[#1976D2] to-[#2196F3] text-white py-2.5 px-4 text-sm font-semibold shadow-sm hover:opacity-95 transition-opacity disabled:opacity-50 cursor-pointer"
                    >
                      Terapkan Angka Ini ke Formulir Saya
                    </motion.button>
                  </motion.div>
                )}

                {activeSubTab === "detail" && prediction && (
                  <motion.div
                    key="tab-detail"
                    initial={{ opacity: 0, y: 10 }}
                    animate={{ opacity: 1, y: 0 }}
                    exit={{ opacity: 0, y: -6 }}
                    transition={{ duration: 0.25, ease: EASE_SMOOTH }}
                    className="space-y-4"
                  >
                    <div className="bg-white border border-[#E2E8F0] rounded-2xl p-5 shadow-[0_6px_20px_rgba(15,23,42,0.04)]">
                      <h3 className="text-[11px] font-bold tracking-wider uppercase text-[#475569] mb-2">
                        Perbandingan Kondisi Anda dengan Rata-Rata Pasien
                      </h3>
                      <PatientRadarChart data={prediction.radar} />
                    </div>

                    <div className="bg-white border border-[#E2E8F0] rounded-2xl p-5 shadow-[0_6px_20px_rgba(15,23,42,0.04)]">
                      <h3 className="text-[11px] font-bold tracking-wider uppercase text-[#475569] mb-3">
                        Indikator Kesehatan Jantung Tambahan (Clinical Feature Engineering)
                      </h3>
                      <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                        {feCards.map((card) => {
                          const badgeCls =
                            card.tone === "emerald"
                              ? "bg-[#EFF6FF] text-[#0F172A] border-[#BFDBFE]"
                              : card.tone === "gold"
                              ? "bg-[#FEF6E0] text-[#9A6F05] border-[#F4DFA2]"
                              : "bg-[#FDECEC] text-[#B91C1C] border-[#F8CACA]";
                          return (
                            <div
                              key={card.name}
                              className="rounded-xl border border-[#F1F5F9] bg-[#F8FAFC] p-3.5"
                            >
                              <div className="flex items-center justify-between gap-2">
                                <span className="text-xs font-bold text-[#0F172A]">{card.name}</span>
                                <span
                                  className={`text-[10px] font-bold px-2 py-0.5 rounded-full border ${badgeCls}`}
                                >
                                  {card.tag}
                                </span>
                              </div>
                              <div className="text-xl font-extrabold text-[#0F172A] mt-1">
                                {card.value}
                              </div>
                              <div className="text-[11px] text-[#475569] mt-1 leading-snug">
                                {card.note}
                              </div>
                            </div>
                          );
                        })}
                      </div>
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
