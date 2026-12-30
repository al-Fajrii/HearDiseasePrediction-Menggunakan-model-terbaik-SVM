"use client";

import { useMemo, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { motion } from "framer-motion";
import { Trophy, Layers, Sparkles } from "lucide-react";
import type { ModelRow } from "@/lib/clinical";
import { AnimatedCounter, EASE_SMOOTH } from "@/components/MotionPrimitives";

interface TopModelsComparisonProps {
  models: ModelRow[];
  championModel: string;
}

const BAR_COLORS = ["#1976D2", "#2196F3", "#2563EB", "#7C3AED"];

function getFamily(m: ModelRow): string {
  const key = `${m.model} ${m.nama ?? ""}`.toLowerCase();
  if (key.includes("svm")) return "SVM";
  if (key.includes("knn")) return "KNN";
  if (key.includes("voting") || key.includes("stacking")) return "Ensemble";
  if (key.includes("gaussian") || key.includes("gnb")) return "Naive Bayes";
  if (key.includes("xgb")) return "XGBoost";
  if (key.includes("random forest") || key.includes("rf_")) return "Random Forest";
  if (key.includes("decision") || key.includes("dt_")) return "Decision Tree";
  return m.model;
}

export function TopModelsComparison({
  models,
  championModel,
}: TopModelsComparisonProps) {
  const [mode, setMode] = useState<"overall" | "diverse">("diverse");

  const selectedFour = useMemo(() => {
    const goodFit = models.filter((m) => m.status.toLowerCase().includes("good"));
    const pool = goodFit.length >= 4 ? goodFit : models;

    if (mode === "overall") {
      return pool.slice(0, 4);
    }

    // Best Good Fit model per distinct algorithm family (minimum 4 distinct families)
    const seen = new Set<string>();
    const diverse: ModelRow[] = [];
    for (const m of pool) {
      const fam = getFamily(m);
      if (!seen.has(fam)) {
        seen.add(fam);
        diverse.push(m);
      }
      if (diverse.length === 4) break;
    }
    return diverse.length === 4 ? diverse : pool.slice(0, 4);
  }, [models, mode]);

  // Compute best values among the 4 selected models for winner highlights
  const bestAcc = Math.max(...selectedFour.map((m) => m.acc_test));
  const bestRecall = Math.max(...selectedFour.map((m) => m.recall));
  const bestPrec = Math.max(...selectedFour.map((m) => m.precision));
  const bestF1 = Math.max(...selectedFour.map((m) => m.f1));
  const bestAuc = Math.max(...selectedFour.map((m) => m.roc_auc));
  const bestFn = Math.min(...selectedFour.map((m) => m.fn));

  const chartData = [
    {
      metric: "Akurasi",
      ...Object.fromEntries(
        selectedFour.map((m) => [m.model, Number((m.acc_test * 100).toFixed(2))])
      ),
    },
    {
      metric: "Recall",
      ...Object.fromEntries(
        selectedFour.map((m) => [m.model, Number((m.recall * 100).toFixed(2))])
      ),
    },
    {
      metric: "Precision",
      ...Object.fromEntries(
        selectedFour.map((m) => [m.model, Number((m.precision * 100).toFixed(2))])
      ),
    },
    {
      metric: "F1-Score",
      ...Object.fromEntries(
        selectedFour.map((m) => [m.model, Number((m.f1 * 100).toFixed(2))])
      ),
    },
    {
      metric: "ROC-AUC",
      ...Object.fromEntries(
        selectedFour.map((m) => [m.model, Number((m.roc_auc * 100).toFixed(2))])
      ),
    },
  ];

  return (
    <section className="bg-white border border-[#E2E8F0] rounded-2xl p-4 sm:p-6 shadow-[0_6px_20px_rgba(15,23,42,0.04)] space-y-5">
      {/* Header + Mode Switcher */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
        <div>
          <span className="text-[11px] font-bold tracking-wider uppercase text-[#1976D2] inline-flex items-center gap-1.5">
            <Trophy className="w-3.5 h-3.5" />
            Perbandingan Top 4 Model Terbaik (Good Fit)
          </span>
          <h2 className="font-display text-xl sm:text-2xl font-bold text-[#0F172A] mt-0.5">
            Head-to-Head Akurasi, Recall, F1-Score &amp; ROC-AUC
          </h2>
        </div>

        <div className="inline-flex bg-[#F8FAFC] border border-[#E2E8F0] rounded-full p-1 self-start sm:self-auto">
          <button
            type="button"
            onClick={() => setMode("diverse")}
            className={`inline-flex items-center gap-1.5 rounded-full px-3 py-1.5 text-xs font-semibold transition-all cursor-pointer ${
              mode === "diverse"
                ? "bg-[#1976D2] text-white shadow-xs"
                : "text-[#475569] hover:text-[#0F172A]"
            }`}
          >
            <Layers className="w-3.5 h-3.5" />
            4 Algoritma Terbaik
          </button>
          <button
            type="button"
            onClick={() => setMode("overall")}
            className={`inline-flex items-center gap-1.5 rounded-full px-3 py-1.5 text-xs font-semibold transition-all cursor-pointer ${
              mode === "overall"
                ? "bg-[#1976D2] text-white shadow-xs"
                : "text-[#475569] hover:text-[#0F172A]"
            }`}
          >
            <Sparkles className="w-3.5 h-3.5" />
            Top 4 Skor Klinis
          </button>
        </div>
      </div>

      {/* 4 Responsive Model Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-3.5">
        {selectedFour.map((m, idx) => {
          const isChamp = m.model === championModel;
          const accent = BAR_COLORS[idx % BAR_COLORS.length];

          return (
            <motion.div
              key={`${mode}-${m.model}`}
              initial={{ opacity: 0, y: 12 }}
              animate={{ opacity: 1, y: 0 }}
              whileHover={{ y: -3 }}
              transition={{ duration: 0.35, delay: idx * 0.05, ease: EASE_SMOOTH }}
              className={`rounded-2xl border p-4 flex flex-col justify-between transition-colors ${
                isChamp
                  ? "bg-[#EFF6FF] border-[#1976D2] ring-1 ring-[#1976D2]/20"
                  : "bg-[#F8FAFC] border-[#E2E8F0]"
              }`}
            >
              <div>
                <div className="flex items-center justify-between gap-2 mb-2">
                  <span
                    className="inline-flex items-center gap-1.5 text-[11px] font-bold px-2.5 py-0.5 rounded-full text-white"
                    style={{ backgroundColor: accent }}
                  >
                    #{idx + 1} {isChamp ? "· Model Aktif" : getFamily(m)}
                  </span>
                  <span className="text-[10px] font-semibold px-2 py-0.5 rounded-full bg-white border border-[#BFDBFE] text-[#0F172A]">
                    {m.status}
                  </span>
                </div>

                <div className="font-bold text-sm text-[#0F172A] leading-snug">
                  {m.model}
                </div>
                <div className="text-[11px] text-[#475569] mt-0.5 line-clamp-1" title={m.nama}>
                  {m.nama || m.model} · {m.scenario}
                </div>

                {/* Primary Metrics: Accuracy & Recall with count-up animation */}
                <div className="grid grid-cols-2 gap-2 mt-3">
                  <div className="rounded-xl bg-white border border-[#F1F5F9] p-2.5">
                    <div className="text-[10px] font-semibold uppercase text-[#475569]">
                      Akurasi Test
                    </div>
                    <div
                      className={`font-mono text-lg font-extrabold tabular-nums mt-0.5 ${
                        m.acc_test === bestAcc ? "text-[#1976D2]" : "text-[#0F172A]"
                      }`}
                    >
                      <AnimatedCounter value={m.acc_test * 100} decimals={1} suffix="%" duration={1.0} />
                    </div>
                  </div>
                  <div className="rounded-xl bg-white border border-[#F1F5F9] p-2.5">
                    <div className="text-[10px] font-semibold uppercase text-[#475569]">
                      Recall
                    </div>
                    <div
                      className={`font-mono text-lg font-extrabold tabular-nums mt-0.5 ${
                        m.recall === bestRecall ? "text-[#1976D2]" : "text-[#0F172A]"
                      }`}
                    >
                      <AnimatedCounter value={m.recall * 100} decimals={1} suffix="%" duration={1.05} />
                    </div>
                  </div>
                </div>
              </div>

              {/* Secondary Metrics List */}
              <div className="mt-3 pt-3 border-t border-[#E2E8F0]/80 space-y-1.5 text-xs">
                <div className="flex justify-between">
                  <span className="text-[#475569]">F1-Score</span>
                  <span
                    className={`font-mono font-bold ${
                      m.f1 === bestF1 ? "text-[#1976D2]" : "text-[#0F172A]"
                    }`}
                  >
                    {(m.f1 * 100).toFixed(2)}%
                  </span>
                </div>
                <div className="flex justify-between">
                  <span className="text-[#475569]">Precision</span>
                  <span
                    className={`font-mono font-bold ${
                      m.precision === bestPrec ? "text-[#1976D2]" : "text-[#0F172A]"
                    }`}
                  >
                    {(m.precision * 100).toFixed(2)}%
                  </span>
                </div>
                <div className="flex justify-between">
                  <span className="text-[#475569]">ROC-AUC</span>
                  <span
                    className={`font-mono font-bold ${
                      m.roc_auc === bestAuc ? "text-[#1976D2]" : "text-[#0F172A]"
                    }`}
                  >
                    {(m.roc_auc * 100).toFixed(2)}%
                  </span>
                </div>
                <div className="flex justify-between">
                  <span className="text-[#475569]">Clinical Score</span>
                  <span className="font-mono font-bold text-[#0F172A]">
                    {(m.clinical_score * 100).toFixed(2)}%
                  </span>
                </div>
                <div className="flex justify-between">
                  <span className="text-[#475569]">Kasus Terlewat (FN)</span>
                  <span
                    className={`font-mono font-bold ${
                      m.fn === bestFn ? "text-[#1976D2]" : "text-[#DC2626]"
                    }`}
                  >
                    {m.fn} pasien
                  </span>
                </div>
              </div>
            </motion.div>
          );
        })}
      </div>

      {/* Grouped Bar Chart Comparison */}
      <div className="rounded-2xl border border-[#F1F5F9] bg-[#F8FAFC] p-4">
        <div className="flex flex-wrap justify-between items-center gap-2 mb-3">
          <h3 className="text-[11px] font-bold tracking-wider uppercase text-[#475569]">
            Grafik Perbandingan Metrik Top 4 Model (%)
          </h3>
          <span className="text-[11px] text-[#475569]">
            Skala 75% – 100% agar perbedaan antar model terlihat jelas
          </span>
        </div>

        <div className="w-full h-[260px] sm:h-[300px]">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={chartData} barGap={4} margin={{ top: 8, right: 8, left: -12, bottom: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" vertical={false} />
              <XAxis
                dataKey="metric"
                tick={{ fontSize: 11, fill: "#0F172A", fontWeight: 600 }}
              />
              <YAxis
                domain={[75, 100]}
                tickFormatter={(v) => `${v}%`}
                tick={{ fontSize: 11, fill: "#475569" }}
              />
              <Tooltip
                formatter={(value) => [`${Number(value).toFixed(2)}%`, ""]}
                contentStyle={{
                  backgroundColor: "#FFFFFF",
                  borderColor: "#E2E8F0",
                  borderRadius: "12px",
                  fontSize: "12px",
                }}
              />
              <Legend wrapperStyle={{ fontSize: "12px", paddingTop: "8px" }} />
              {selectedFour.map((m, idx) => (
                <Bar
                  key={m.model}
                  dataKey={m.model}
                  name={m.model}
                  fill={BAR_COLORS[idx % BAR_COLORS.length]}
                  radius={[5, 5, 0, 0]}
                />
              ))}
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>
    </section>
  );
}
