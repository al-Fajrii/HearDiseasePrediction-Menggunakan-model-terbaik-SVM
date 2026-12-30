"use client";

import { useEffect, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Database, HeartCrack, HeartHandshake, ShieldCheck } from "lucide-react";
import type { DatasetStatsResponse } from "@/lib/clinical";
import { fetchDatasetStats, getCachedDatasetStats } from "@/lib/apiCache";
import {
  AnimatedCounter,
  MotionFadeIn,
  MotionHoverCard,
  MotionItem,
  MotionStagger,
} from "@/components/MotionPrimitives";

const FEATURE_KEYS = [
  "max heart rate",
  "age",
  "resting bp s",
  "cholesterol",
  "oldpeak",
] as const;

export default function DataMedisPage() {
  const [stats, setStats] = useState<DatasetStatsResponse | null>(() =>
    getCachedDatasetStats()
  );
  const [selectedFeature, setSelectedFeature] = useState<string>("max heart rate");
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (stats) return;
    let cancelled = false;
    fetchDatasetStats()
      .then((data) => {
        if (!cancelled) setStats(data);
      })
      .catch(() => {
        if (!cancelled)
          setError("Gagal memuat statistik dataset. Pastikan server FastAPI aktif di port 8000.");
      });
    return () => {
      cancelled = true;
    };
  }, [stats]);

  const donutData = stats
    ? [
        { name: "Terdiagnosis Jantung", value: stats.n_pos, color: "#DC2626" },
        { name: "Jantung Sehat", value: stats.n_neg, color: "#059669" },
      ]
    : [];

  const activeDist = stats ? stats.distributions[selectedFeature] : null;

  return (
    <div className="space-y-6">
      {/* Header always mounts immediately with smooth opening animation */}
      <MotionFadeIn y={16}>
        <span className="inline-flex items-center gap-1.5 rounded-full bg-[#EFF6FF] text-[#0F172A] border border-[#BFDBFE] px-3 py-1 text-xs font-semibold mb-2">
          Basis Data Klinis
        </span>
        <h1 className="font-display text-2xl sm:text-[2rem] font-bold tracking-tight text-[#0F172A]">
          Pola dari {(stats?.total ?? 918).toLocaleString("id-ID")} Rekam Medis Pasien Jantung
        </h1>
        <p className="text-sm sm:text-[15px] text-[#475569] mt-1.5 max-w-3xl leading-relaxed">
          Evaluasi pada sistem ini dipelajari dari{" "}
          <strong>{stats?.total ?? 918} rekam medis pasien terverifikasi</strong> (Mendeley Data, CC
          BY 4.0) yang mencakup pemeriksaan tanda vital, laboratorium, dan uji EKG.
        </p>
      </MotionFadeIn>

      {error ? (
        <MotionFadeIn delay={0.05}>
          <div className="bg-[#FFF5F5] border border-[#F8CACA] rounded-2xl p-6 text-sm text-[#991B1B]">
            {error}
          </div>
        </MotionFadeIn>
      ) : !stats ? (
        <div className="space-y-6 animate-pulse">
          <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
            {[0, 1, 2, 3].map((i) => (
              <div key={i} className="h-28 rounded-2xl bg-white/80 border border-[#E2E8F0]" />
            ))}
          </div>
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
            <div className="lg:col-span-5 h-[330px] rounded-2xl bg-white/80 border border-[#E2E8F0]" />
            <div className="lg:col-span-7 h-[330px] rounded-2xl bg-white/80 border border-[#E2E8F0]" />
          </div>
        </div>
      ) : (
        <>
          {/* KPI Grid — staggered entrance + count-up numbers from 1 */}
          <MotionStagger stagger={0.07} className="grid grid-cols-2 lg:grid-cols-4 gap-4">
            {[
              {
                icon: Database,
                num: stats.total,
                decimals: 0,
                suffix: "",
                useGrouping: true,
                desc: "Total rekam medis unik",
                accent: "text-[#0F172A]",
              },
              {
                icon: HeartCrack,
                num: stats.n_pos,
                decimals: 0,
                suffix: "",
                useGrouping: false,
                desc: `Pasien terdiagnosis penyakit jantung (${stats.pct_pos}%)`,
                accent: "text-[#DC2626]",
              },
              {
                icon: HeartHandshake,
                num: stats.n_neg,
                decimals: 0,
                suffix: "",
                useGrouping: false,
                desc: `Pasien jantung sehat (${stats.pct_neg}%)`,
                accent: "text-[#059669]",
              },
              {
                icon: ShieldCheck,
                num: stats.recall * 100,
                decimals: 1,
                suffix: "%",
                useGrouping: false,
                desc: "Tingkat keberhasilan deteksi kasus positif",
                accent: "text-[#1976D2]",
              },
            ].map(({ icon: Icon, num, decimals, suffix, useGrouping, desc, accent }) => (
              <MotionItem key={desc}>
                <MotionHoverCard className="h-full">
                  <div className="h-full bg-white border border-[#E2E8F0] rounded-2xl p-5 shadow-[0_6px_20px_rgba(15,23,42,0.04)]">
                    <Icon className={`w-5 h-5 mb-2 ${accent}`} />
                    <div className={`font-mono text-2xl sm:text-3xl font-extrabold ${accent}`}>
                      <AnimatedCounter
                        value={num}
                        decimals={decimals}
                        suffix={suffix}
                        useGrouping={useGrouping}
                        duration={1.2}
                      />
                    </div>
                    <div className="text-xs text-[#475569] mt-1 leading-snug">{desc}</div>
                  </div>
                </MotionHoverCard>
              </MotionItem>
            ))}
          </MotionStagger>

          {/* Donut + Chest Pain Grouped Bar — staggered cards */}
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
            <MotionFadeIn
              delay={0.12}
              y={16}
              className="lg:col-span-5 bg-white border border-[#E2E8F0] rounded-2xl p-5 shadow-[0_6px_20px_rgba(15,23,42,0.04)]"
            >
              <h2 className="text-[11px] font-bold tracking-wider uppercase text-[#475569] mb-3">
                Proporsi Pasien pada Rekam Medis
              </h2>
              <div className="w-full h-[270px]">
                <ResponsiveContainer width="100%" height="100%">
                  <PieChart>
                    <Pie
                      data={donutData}
                      dataKey="value"
                      nameKey="name"
                      innerRadius={64}
                      outerRadius={98}
                      paddingAngle={3}
                      animationBegin={180}
                      animationDuration={650}
                    >
                      {donutData.map((entry) => (
                        <Cell key={entry.name} fill={entry.color} />
                      ))}
                    </Pie>
                    <Tooltip
                      contentStyle={{
                        borderRadius: "12px",
                        borderColor: "#E2E8F0",
                        fontSize: "12px",
                      }}
                    />
                    <Legend wrapperStyle={{ fontSize: "12px" }} />
                  </PieChart>
                </ResponsiveContainer>
              </div>
            </MotionFadeIn>

            <MotionFadeIn
              delay={0.18}
              y={16}
              className="lg:col-span-7 bg-white border border-[#E2E8F0] rounded-2xl p-5 shadow-[0_6px_20px_rgba(15,23,42,0.04)]"
            >
              <h2 className="text-[11px] font-bold tracking-wider uppercase text-[#475569] mb-3">
                Jumlah Kasus Berdasarkan Keluhan Nyeri Dada
              </h2>
              <div className="w-full h-[270px]">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={stats.chest_pain_breakdown} barGap={6}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#F1F5F9" vertical={false} />
                    <XAxis dataKey="label" tick={{ fontSize: 11, fill: "#475569" }} />
                    <YAxis tick={{ fontSize: 11, fill: "#475569" }} />
                    <Tooltip
                      contentStyle={{
                        borderRadius: "12px",
                        borderColor: "#E2E8F0",
                        fontSize: "12px",
                      }}
                    />
                    <Legend wrapperStyle={{ fontSize: "12px" }} />
                    <Bar
                      dataKey="sakit"
                      name="Sakit Jantung"
                      fill="#DC2626"
                      radius={[6, 6, 0, 0]}
                      animationBegin={220}
                      animationDuration={650}
                    />
                    <Bar
                      dataKey="sehat"
                      name="Sehat"
                      fill="#059669"
                      radius={[6, 6, 0, 0]}
                      animationBegin={260}
                      animationDuration={650}
                    />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </MotionFadeIn>
          </div>

          {/* Distribution Explorer */}
          <MotionFadeIn
            delay={0.24}
            y={16}
            className="bg-white border border-[#E2E8F0] rounded-2xl p-5 shadow-[0_6px_20px_rgba(15,23,42,0.04)]"
          >
            <h2 className="text-[11px] font-bold tracking-wider uppercase text-[#475569] mb-4">
              Perbandingan Nilai Pemeriksaan: Jantung Sehat vs Penyakit Jantung
            </h2>

            <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-center">
              <div className="lg:col-span-4 space-y-3">
                <label htmlFor="feat-select" className="block text-xs font-semibold text-[#0F172A]">
                  Pilih Parameter Pemeriksaan
                </label>
                <select
                  id="feat-select"
                  value={selectedFeature}
                  onChange={(e) => setSelectedFeature(e.target.value)}
                  className="w-full rounded-xl border border-[#E2E8F0] bg-[#F8FAFC] px-3 py-2.5 text-sm font-medium focus:outline-none focus:border-[#1976D2]"
                >
                  {FEATURE_KEYS.map((k) => (
                    <option key={k} value={k}>
                      {stats.distributions[k]?.label ?? k}
                    </option>
                  ))}
                </select>

                {activeDist && (
                  <div className="rounded-xl bg-[#F8FAFC] border border-[#E2E8F0] p-4 space-y-2 text-xs sm:text-sm">
                    <div className="flex justify-between items-center">
                      <span className="text-[#065F46] font-semibold">Median Pasien Sehat</span>
                      <span className="font-mono font-bold bg-white border border-[#A7F3D0] px-2.5 py-0.5 rounded-lg text-[#059669]">
                        {activeDist.median_sehat}
                      </span>
                    </div>
                    <div className="flex justify-between items-center">
                      <span className="text-[#991B1B] font-semibold">Median Pasien Jantung</span>
                      <span className="font-mono font-bold bg-white border border-[#FECACA] px-2.5 py-0.5 rounded-lg text-[#DC2626]">
                        {activeDist.median_sakit}
                      </span>
                    </div>
                  </div>
                )}
              </div>

              <div className="lg:col-span-8 h-[270px]">
                {activeDist && (
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={activeDist.bins} barGap={2}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#F1F5F9" vertical={false} />
                      <XAxis dataKey="bin" tick={{ fontSize: 10, fill: "#475569" }} />
                      <YAxis tick={{ fontSize: 11, fill: "#475569" }} />
                      <Tooltip
                        labelFormatter={(_, payload) =>
                          payload?.[0]?.payload?.range
                            ? `Rentang: ${payload[0].payload.range}`
                            : ""
                        }
                        contentStyle={{
                          borderRadius: "12px",
                          borderColor: "#E2E8F0",
                          fontSize: "12px",
                        }}
                      />
                      <Legend wrapperStyle={{ fontSize: "12px" }} />
                      <Bar
                        dataKey="sehat"
                        name="Jantung Sehat"
                        fill="#059669"
                        fillOpacity={0.8}
                        radius={[4, 4, 0, 0]}
                        animationDuration={500}
                      />
                      <Bar
                        dataKey="sakit"
                        name="Penyakit Jantung"
                        fill="#DC2626"
                        fillOpacity={0.8}
                        radius={[4, 4, 0, 0]}
                        animationDuration={500}
                      />
                    </BarChart>
                  </ResponsiveContainer>
                )}
              </div>
            </div>
          </MotionFadeIn>
        </>
      )}
    </div>
  );
}
