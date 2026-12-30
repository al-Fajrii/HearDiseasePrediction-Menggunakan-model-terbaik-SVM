"use client";

import { useEffect, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import {
  Award,
  CheckCircle2,
  Download,
  FileSpreadsheet,
  Image as ImageIcon,
  Search,
  Sparkles,
  Table2,
  Upload,
} from "lucide-react";
import type { BatchRow, ModelArenaResponse } from "@/lib/clinical";
import { fetchModelArena, getCachedModelArena } from "@/lib/apiCache";
import { TopModelsComparison } from "@/components/TopModelsComparison";
import { AnimatedCounter, EASE_SMOOTH, MotionFadeIn } from "@/components/MotionPrimitives";

export default function AkurasiPage() {
  const [arena, setArena] = useState<ModelArenaResponse | null>(() =>
    getCachedModelArena()
  );
  const [error, setError] = useState<string | null>(null);
  const [search, setSearch] = useState("");
  const [activeFigIdx, setActiveFigIdx] = useState(0);
  const [advancedTab, setAdvancedTab] = useState<"table" | "figures" | "batch">("table");

  // Batch testing state
  const [batchRows, setBatchRows] = useState<BatchRow[] | null>(null);
  const [batchLoading, setBatchLoading] = useState(false);
  const [batchError, setBatchError] = useState<string | null>(null);

  useEffect(() => {
    if (arena) return;
    let cancelled = false;
    fetchModelArena()
      .then((data) => {
        if (!cancelled) setArena(data);
      })
      .catch(() => {
        if (!cancelled)
          setError("Gagal memuat data validasi model. Pastikan server FastAPI aktif di port 8000.");
      });
    return () => {
      cancelled = true;
    };
  }, [arena]);

  const runBatchDemo = async () => {
    setBatchLoading(true);
    setBatchError(null);
    try {
      const r = await fetch("/api/ml/batch-demo");
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      const data = await r.json();
      setBatchRows(data.rows);
    } catch {
      setBatchError("Gagal menjalankan uji contoh 20 rekam medis.");
    } finally {
      setBatchLoading(false);
    }
  };

  const handleCsvUpload = async (file: File) => {
    setBatchLoading(true);
    setBatchError(null);
    try {
      const form = new FormData();
      form.append("file", file);
      const r = await fetch("/api/ml/batch-predict", { method: "POST", body: form });
      const data = await r.json();
      if (!r.ok) throw new Error(data.detail || "Gagal memproses CSV");
      setBatchRows(data.rows);
    } catch (err) {
      setBatchError(err instanceof Error ? err.message : "Gagal memproses file CSV.");
    } finally {
      setBatchLoading(false);
    }
  };

  const downloadBatchCsv = () => {
    if (!batchRows || batchRows.length === 0) return;
    const headers = [
      "No",
      "Usia",
      "Gender",
      "Tensi",
      "Kolesterol",
      "Risiko_Pct",
      "Hasil_Evaluasi",
      "Diagnosis_Medis",
    ];
    const lines = [
      headers.join(","),
      ...batchRows.map((r) =>
        [
          r.no,
          r.age,
          r.sex,
          r.bp,
          r.cholesterol,
          r.risk_pct,
          `"${r.prediction}"`,
          r.actual ?? "",
        ].join(",")
      ),
    ];
    const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "hasil_uji_massal_cardiocdss.csv";
    a.click();
    URL.revokeObjectURL(url);
  };

  const champion = arena?.champion;
  const filteredModels = (arena?.models ?? []).filter(
    (m) =>
      m.model.toLowerCase().includes(search.toLowerCase()) ||
      m.scenario.toLowerCase().includes(search.toLowerCase()) ||
      m.status.toLowerCase().includes(search.toLowerCase())
  );
  const activeFig = arena?.figures[activeFigIdx];

  return (
    <div className="space-y-6">
      {/* Header always mounts immediately with smooth opening animation */}
      <MotionFadeIn y={16}>
        <span className="inline-flex items-center gap-1.5 rounded-full bg-[#FEF6E0] text-[#9A6F05] border border-[#F4DFA2] px-3 py-1 text-xs font-semibold mb-2">
          Transparansi &amp; Validasi Akurasi
        </span>
        <h1 className="font-display text-2xl sm:text-[2rem] font-bold tracking-tight text-[#0F172A]">
          Seberapa Akurat Sistem Evaluasi Ini?
        </h1>
        <p className="text-sm sm:text-[15px] text-[#475569] mt-1.5 max-w-3xl leading-relaxed">
          Sistem dievaluasi pada 184 pasien uji independen dan menyeleksi model terbaik dari{" "}
          <strong>{arena?.total_models ?? 23} pengujian algoritma</strong> yang lulus uji bebas{" "}
          <em>overfitting</em>, dengan prioritas utama meminimalkan kasus penyakit jantung yang
          terlewat.
        </p>
      </MotionFadeIn>

      {error ? (
        <MotionFadeIn delay={0.05}>
          <div className="bg-[#FFF5F5] border border-[#F8CACA] rounded-2xl p-6 text-sm text-[#991B1B]">
            {error}
          </div>
        </MotionFadeIn>
      ) : !arena || !champion ? (
        <div className="space-y-6 animate-pulse">
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
            <div className="lg:col-span-7 h-56 rounded-2xl bg-white/80 border border-[#E2E8F0]" />
            <div className="lg:col-span-5 h-56 rounded-2xl bg-white/80 border border-[#E2E8F0]" />
          </div>
          <div className="h-[420px] rounded-2xl bg-white/80 border border-[#E2E8F0]" />
        </div>
      ) : (
        <>
          {/* Champion Card + Confusion Matrix — staggered entrance */}
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
            <MotionFadeIn
              delay={0.08}
              y={16}
              className="lg:col-span-7 rounded-2xl p-6 text-white bg-gradient-to-br from-[#0D47A1] via-[#1565C0] to-[#1E88E5] shadow-[0_12px_30px_rgba(13,71,161,0.24)] flex flex-col justify-between"
            >
          <div>
            <div className="flex flex-wrap justify-between items-center gap-2">
              <span className="inline-flex items-center gap-1.5 bg-white/18 backdrop-blur-xs border border-white/25 rounded-full px-3 py-1 text-[11px] font-bold tracking-wide">
                <Award className="w-3.5 h-3.5" />
                MODEL EVALUASI AKTIF
              </span>
              <span className="text-xs text-white/90 font-medium">
                Tervalidasi Stabil ({champion.status})
              </span>
            </div>

            <h2 className="font-display text-2xl font-bold mt-4">
              Support Vector Machine — Kernel RBF ({champion.model})
            </h2>

            <div className="mt-3 flex flex-wrap items-baseline gap-2.5">
              <span className="font-mono text-4xl sm:text-5xl font-extrabold tracking-tight">
                <AnimatedCounter value={champion.recall * 100} decimals={1} suffix="%" duration={1.2} />
              </span>
              <span className="text-sm text-white/90 font-medium">
                Tingkat Deteksi Kasus Positif (Recall)
              </span>
            </div>
          </div>

          <div className="grid grid-cols-3 gap-4 mt-6 pt-4 border-t border-white/20 text-xs sm:text-sm">
            <div>
              <div className="text-white/75 text-xs">F1-Score</div>
              <div className="font-mono font-bold text-base mt-0.5">
                <AnimatedCounter value={champion.f1 * 100} decimals={2} suffix="%" duration={1.15} />
              </div>
            </div>
            <div>
              <div className="text-white/75 text-xs">ROC-AUC</div>
              <div className="font-mono font-bold text-base mt-0.5">
                <AnimatedCounter value={champion.roc_auc * 100} decimals={2} suffix="%" duration={1.15} />
              </div>
            </div>
            <div>
              <div className="text-white/75 text-xs">Kasus Terlewat</div>
              <div className="font-mono font-bold text-base mt-0.5">
                <AnimatedCounter value={champion.fn} duration={0.8} /> / {champion.tp + champion.fn}
              </div>
            </div>
          </div>
            </MotionFadeIn>

            <MotionFadeIn
              delay={0.14}
              y={16}
              className="lg:col-span-5 bg-white border border-[#E2E8F0] rounded-2xl p-5 shadow-[0_6px_20px_rgba(15,23,42,0.04)] flex flex-col justify-between"
            >
          <div className="flex justify-between items-center mb-3">
            <h2 className="text-[11px] font-bold tracking-wider uppercase text-[#475569]">
              Confusion Matrix (184 Pasien Uji)
            </h2>
            <span className="text-xs text-[#475569]">Independen</span>
          </div>

          <div className="grid grid-cols-2 gap-3 flex-1">
            <div className="rounded-xl bg-[#ECFDF5] border border-[#A7F3D0] p-4 flex flex-col justify-center items-center text-center">
              <div className="font-mono text-3xl font-extrabold text-[#065F46]">
                <AnimatedCounter value={champion.tn} duration={1.0} />
              </div>
              <div className="text-xs font-semibold text-[#065F46] mt-1">
                Sehat Tepat (TN)
              </div>
            </div>
            <div className="rounded-xl bg-[#FFFBEB] border border-[#FDE68A] p-4 flex flex-col justify-center items-center text-center">
              <div className="font-mono text-3xl font-extrabold text-[#92400E]">
                <AnimatedCounter value={champion.fp} duration={1.0} />
              </div>
              <div className="text-xs font-semibold text-[#92400E] mt-1">
                Saran Cek Dini (FP)
              </div>
            </div>
            <div className="rounded-xl bg-[#FEF2F2] border border-[#FECACA] p-4 flex flex-col justify-center items-center text-center">
              <div className="font-mono text-3xl font-extrabold text-[#991B1B]">
                <AnimatedCounter value={champion.fn} duration={0.8} />
              </div>
              <div className="text-xs font-semibold text-[#991B1B] mt-1">
                Kasus Terlewat (FN)
              </div>
            </div>
            <div className="rounded-xl bg-[#ECFDF5] border border-[#059669]/40 p-4 flex flex-col justify-center items-center text-center">
              <div className="font-mono text-3xl font-extrabold text-[#059669]">
                <AnimatedCounter value={champion.tp} duration={1.1} />
              </div>
              <div className="text-xs font-semibold text-[#065F46] mt-1">
                Sakit Tepat (TP)
              </div>
            </div>
          </div>
            </MotionFadeIn>
          </div>

          {/* Top 4 Best Models Comparison (Cards + Grouped Bar Chart) */}
          <MotionFadeIn delay={0.2} y={16}>
            <TopModelsComparison models={arena.models} championModel={arena.champion.model} />
          </MotionFadeIn>

          {/* Consolidated Advanced Research Panel */}
          <MotionFadeIn delay={0.26} y={16}>
        <section className="bg-white border border-[#E2E8F0] rounded-2xl p-4 sm:p-6 shadow-[0_6px_20px_rgba(15,23,42,0.04)] space-y-5">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 pb-3 border-b border-[#EFF6FF]">
            <div>
              <span className="text-[11px] font-bold tracking-wider uppercase text-[#475569]">
                Detail Eksperimen &amp; Uji Lanjutan
              </span>
              <h2 className="font-display text-lg sm:text-xl font-bold text-[#0F172A] mt-0.5">
                Tabel Lengkap, Kurva Evaluasi &amp; Uji Massal CSV
              </h2>
            </div>

            <div className="isolate grid grid-cols-3 gap-1 bg-[#F8FAFC] border border-[#E2E8F0] rounded-full p-1">
              {[
                { id: "table" as const, label: `23 Model`, icon: Table2 },
                { id: "figures" as const, label: "Kurva 300 DPI", icon: ImageIcon },
                { id: "batch" as const, label: "Uji CSV", icon: FileSpreadsheet },
              ].map(({ id, label, icon: Icon }) => {
                const active = advancedTab === id;
                return (
                  <button
                    key={id}
                    type="button"
                    onClick={() => setAdvancedTab(id)}
                    className={`relative inline-flex items-center justify-center rounded-full px-3 py-1.5 text-xs font-semibold transition-colors cursor-pointer focus:outline-none focus-visible:ring-2 focus-visible:ring-[#1976D2]/40 ${
                      active ? "text-white" : "text-[#475569] hover:text-[#0F172A]"
                    }`}
                  >
                    {active && (
                      <motion.span
                        layoutId="advancedArenaTab"
                        transition={{ type: "spring", stiffness: 430, damping: 34 }}
                        className="absolute inset-0 rounded-full bg-gradient-to-r from-[#0F172A] to-[#1976D2] shadow-sm z-0"
                      />
                    )}
                    <span className="relative z-10 inline-flex items-center gap-1.5">
                      <Icon className="w-3.5 h-3.5 shrink-0 hidden sm:inline" />
                      <span className="whitespace-nowrap">{label}</span>
                    </span>
                  </button>
                );
              })}
            </div>
          </div>

          <AnimatePresence mode="wait">
            {advancedTab === "table" && (
              <motion.div
                key="adv-table"
                initial={{ opacity: 0, y: 8 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -6 }}
                transition={{ duration: 0.22, ease: EASE_SMOOTH }}
                className="space-y-3"
              >
                <div className="flex flex-wrap justify-between items-center gap-2">
                  <p className="text-xs text-[#475569]">
                    Menampilkan {filteredModels.length} dari {arena.total_models} model pengujian.
                  </p>
                  <div className="relative w-full sm:w-64">
                    <Search className="w-4 h-4 text-[#475569] absolute left-3 top-1/2 -translate-y-1/2" />
                    <input
                      type="text"
                      placeholder="Cari model atau skenario..."
                      value={search}
                      onChange={(e) => setSearch(e.target.value)}
                      className="w-full rounded-full border border-[#E2E8F0] bg-[#F8FAFC] pl-9 pr-3 py-1.5 text-xs focus:outline-none focus:border-[#1976D2]"
                    />
                  </div>
                </div>

                <div className="overflow-x-auto -mx-2 px-2">
                  <table className="w-full text-left border-collapse text-xs min-w-[680px]">
                    <thead>
                      <tr className="border-b border-[#E2E8F0] text-[#475569] uppercase text-[10px] tracking-wider">
                        <th className="py-2.5 pr-3">Model</th>
                        <th className="py-2.5 px-2">Skenario</th>
                        <th className="py-2.5 px-2 text-right">Clinical</th>
                        <th className="py-2.5 px-2 text-right">Acc Test</th>
                        <th className="py-2.5 px-2 text-right">Recall</th>
                        <th className="py-2.5 px-2 text-right">F1-Score</th>
                        <th className="py-2.5 px-2 text-right">ROC-AUC</th>
                        <th className="py-2.5 px-2 text-right">FN</th>
                        <th className="py-2.5 pl-2">Status</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#EFF6FF]">
                      {filteredModels.map((m) => {
                        const isChamp = m.model === champion.model;
                        const isGood = m.status.toLowerCase().includes("good");
                        return (
                          <tr
                            key={m.model}
                            className={isChamp ? "bg-[#EFF6FF] font-semibold" : "hover:bg-[#F8FAFC]"}
                          >
                            <td className="py-2.5 pr-3 font-semibold text-[#0F172A] whitespace-nowrap">
                              {m.model}
                              {isChamp && (
                                <span className="ml-2 text-[10px] px-2 py-0.5 rounded-full bg-[#1976D2] text-white">
                                  Aktif
                                </span>
                              )}
                            </td>
                            <td className="py-2.5 px-2 text-[#475569] whitespace-nowrap">
                              {m.scenario}
                            </td>
                            <td className="py-2.5 px-2 text-right font-mono">
                              {(m.clinical_score * 100).toFixed(1)}%
                            </td>
                            <td className="py-2.5 px-2 text-right font-mono">
                              {(m.acc_test * 100).toFixed(1)}%
                            </td>
                            <td className="py-2.5 px-2 text-right font-mono font-bold text-[#1976D2]">
                              {(m.recall * 100).toFixed(1)}%
                            </td>
                            <td className="py-2.5 px-2 text-right font-mono">
                              {(m.f1 * 100).toFixed(1)}%
                            </td>
                            <td className="py-2.5 px-2 text-right font-mono">
                              {(m.roc_auc * 100).toFixed(1)}%
                            </td>
                            <td className="py-2.5 px-2 text-right font-mono">{m.fn}</td>
                            <td className="py-2.5 pl-2 whitespace-nowrap">
                              <span
                                className={`inline-flex px-2 py-0.5 rounded-full text-[10px] font-semibold border ${
                                  isGood
                                    ? "bg-[#EFF6FF] text-[#0F172A] border-[#BFDBFE]"
                                    : "bg-[#FEF6E0] text-[#92400E] border-[#F4DFA2]"
                                }`}
                              >
                                {m.status}
                              </span>
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              </motion.div>
            )}

            {advancedTab === "figures" && arena.figures.length > 0 && (
              <motion.div
                key="adv-figures"
                initial={{ opacity: 0, y: 8 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -6 }}
                transition={{ duration: 0.22, ease: EASE_SMOOTH }}
                className="space-y-4"
              >
                <div className="flex overflow-x-auto sm:overflow-visible no-scrollbar sm:flex-wrap gap-2 py-1">
                  {arena.figures.map((fig, idx) => (
                    <button
                      key={fig.filename}
                      type="button"
                      onClick={() => setActiveFigIdx(idx)}
                      className={`shrink-0 rounded-full px-3.5 py-1.5 text-xs font-semibold whitespace-nowrap transition-all cursor-pointer ${
                        activeFigIdx === idx
                          ? "bg-[#1976D2] text-white"
                          : "bg-[#F8FAFC] border border-[#E2E8F0] text-[#475569] hover:text-[#0F172A]"
                      }`}
                    >
                      {fig.title}
                    </button>
                  ))}
                </div>

                {activeFig && (
                  <div className="rounded-xl border border-[#F1F5F9] bg-[#F8FAFC] p-4 space-y-2">
                    {/* eslint-disable-next-line @next/next/no-img-element */}
                    <img
                      src={activeFig.url}
                      alt={activeFig.title}
                      className="w-full h-auto rounded-lg bg-white"
                    />
                    <p className="text-xs text-[#475569] text-center">{activeFig.caption}</p>
                  </div>
                )}
              </motion.div>
            )}

            {advancedTab === "batch" && (
              <motion.div
                key="adv-batch"
                initial={{ opacity: 0, y: 8 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -6 }}
                transition={{ duration: 0.22, ease: EASE_SMOOTH }}
                className="space-y-4"
              >
                <div className="flex flex-wrap justify-between items-center gap-3">
                  <p className="text-xs text-[#475569]">
                    Unggah file CSV (11 fitur klinis) atau jalankan contoh 20 rekam medis untuk
                    evaluasi massal.
                  </p>
                  <div className="flex flex-wrap gap-2">
                    <label className="inline-flex items-center gap-2 rounded-full border border-[#E2E8F0] bg-[#F8FAFC] hover:border-[#1976D2] px-4 py-2 text-xs font-semibold text-[#0F172A] cursor-pointer">
                      <Upload className="w-3.5 h-3.5" />
                      Unggah CSV
                      <input
                        type="file"
                        accept=".csv"
                        className="hidden"
                        onChange={(e) => {
                          const f = e.target.files?.[0];
                          if (f) handleCsvUpload(f);
                        }}
                      />
                    </label>
                    <button
                      type="button"
                      onClick={runBatchDemo}
                      disabled={batchLoading}
                      className="inline-flex items-center gap-1.5 rounded-full bg-[#1976D2] text-white px-4 py-2 text-xs font-semibold hover:bg-[#0F172A] disabled:opacity-50 cursor-pointer"
                    >
                      <Sparkles className="w-3.5 h-3.5" />
                      {batchLoading ? "Memproses..." : "Uji Contoh 20 Rekam Medis"}
                    </button>
                    {batchRows && batchRows.length > 0 && (
                      <button
                        type="button"
                        onClick={downloadBatchCsv}
                        className="inline-flex items-center gap-1.5 rounded-full border border-[#1976D2] text-[#0F172A] bg-[#EFF6FF] px-4 py-2 text-xs font-semibold hover:bg-[#E2E8F0] cursor-pointer"
                      >
                        <Download className="w-3.5 h-3.5" />
                        Unduh CSV
                      </button>
                    )}
                  </div>
                </div>

                {batchError && (
                  <div className="rounded-xl bg-[#FFF5F5] border border-[#F8CACA] p-3 text-xs text-[#991B1B]">
                    {batchError}
                  </div>
                )}

                {batchRows ? (
                  <div className="overflow-x-auto">
                    <table className="w-full text-left border-collapse text-xs">
                      <thead>
                        <tr className="border-b border-[#E2E8F0] text-[#475569] uppercase text-[10px]">
                          <th className="py-2 pr-3">No</th>
                          <th className="py-2 px-2">Usia</th>
                          <th className="py-2 px-2">Gender</th>
                          <th className="py-2 px-2">Tensi</th>
                          <th className="py-2 px-2">Kolesterol</th>
                          <th className="py-2 px-2 text-right">Risiko (%)</th>
                          <th className="py-2 px-2">Hasil Evaluasi</th>
                          {batchRows[0]?.actual && <th className="py-2 pl-2">Diagnosis Medis</th>}
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-[#EFF6FF]">
                        {batchRows.map((row) => (
                          <tr key={row.no} className="hover:bg-[#F8FAFC]">
                            <td className="py-2 pr-3 font-mono">{row.no}</td>
                            <td className="py-2 px-2">{row.age} thn</td>
                            <td className="py-2 px-2">{row.sex}</td>
                            <td className="py-2 px-2 font-mono">{row.bp} mmHg</td>
                            <td className="py-2 px-2 font-mono">{row.cholesterol} mg/dL</td>
                            <td className="py-2 px-2 text-right font-mono font-bold">
                              {row.risk_pct.toFixed(1)}%
                            </td>
                            <td className="py-2 px-2">
                              <span
                                className={`inline-flex px-2 py-0.5 rounded-full text-[10px] font-semibold ${
                                  row.label === 1
                                    ? "bg-[#FEF6E0] text-[#92400E]"
                                    : "bg-[#EFF6FF] text-[#0F172A]"
                                }`}
                              >
                                {row.prediction}
                              </span>
                            </td>
                            {row.actual && (
                              <td className="py-2 pl-2">
                                <span className="inline-flex items-center gap-1 font-medium">
                                  {row.correct && (
                                    <CheckCircle2 className="w-3.5 h-3.5 text-[#1976D2]" />
                                  )}
                                  {row.actual}
                                </span>
                              </td>
                            )}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                ) : (
                  <div className="rounded-xl border border-dashed border-[#E2E8F0] bg-[#F8FAFC] p-6 text-center text-xs text-[#475569] flex flex-col items-center gap-1.5">
                    <FileSpreadsheet className="w-5 h-5 text-[#9CA3AF]" />
                    <span>Belum ada data batch diuji. Klik tombol di atas untuk memulai.</span>
                  </div>
                )}
              </motion.div>
            )}
          </AnimatePresence>
        </section>
      </MotionFadeIn>
        </>
      )}
    </div>
  );
}
