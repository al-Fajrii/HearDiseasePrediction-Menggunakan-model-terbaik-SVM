"use client";

import Link from "next/link";
import { motion } from "framer-motion";
import {
  AlertTriangle,
  ArrowRight,
  BarChart3,
  CheckCircle2,
  ClipboardList,
  FileDown,
  FileHeart,
  ShieldCheck,
  Sparkles,
  Stethoscope,
  Trophy,
} from "lucide-react";
import {
  EASE_SMOOTH,
  MotionFadeIn,
  MotionHoverCard,
  MotionItem,
  MotionStagger,
} from "@/components/MotionPrimitives";
import { HeroModelCard3D } from "@/components/HeroModelCard3D";

const JOURNEY = [
  {
    step: "01",
    icon: ClipboardList,
    title: "Masukkan Data Pemeriksaan",
    desc: "Isi keluhan dada, tekanan darah, kolesterol, gula darah, dan catatan EKG — atau coba cepat dengan 4 profil contoh.",
    accent: "from-[#42A5F5] to-[#1976D2]",
  },
  {
    step: "02",
    icon: Sparkles,
    title: "Pahami Skor & Pemicu Risiko",
    desc: "Lihat estimasi risiko, faktor dominan dua arah, simulasi perbaikan gaya hidup, dan perbandingan Radar Chart.",
    accent: "from-[#1976D2] to-[#1E293B]",
  },
  {
    step: "03",
    icon: FileHeart,
    title: "Bawa Ringkasan ke Dokter",
    desc: "Unduh lembar ringkasan HTML siap cetak beserta daftar pertanyaan diskusi agar konsultasi bersama dokter lebih terarah.",
    accent: "from-[#1E293B] to-[#0F172A]",
  },
];

export default function BerandaPage() {
  return (
    <div className="space-y-12 sm:space-y-14">
      {/* HERO SECTION */}
      <section className="relative overflow-hidden rounded-3xl bg-white border border-[#E2E8F0] p-6 sm:p-10 shadow-[0_12px_36px_rgba(15,23,42,0.06)]">
        {/* Ambient breathing floating glow orbs */}
        <motion.div
          aria-hidden="true"
          animate={{ x: [0, 14, 0], y: [0, -10, 0], scale: [1, 1.08, 1] }}
          transition={{ duration: 8, repeat: Infinity, ease: "easeInOut" }}
          className="pointer-events-none absolute -top-24 -right-24 w-72 h-72 rounded-full bg-[#1976D2]/10 blur-3xl"
        />
        <motion.div
          aria-hidden="true"
          animate={{ x: [0, -12, 0], y: [0, 12, 0], scale: [1, 1.1, 1] }}
          transition={{ duration: 9.5, repeat: Infinity, ease: "easeInOut" }}
          className="pointer-events-none absolute -bottom-24 -left-24 w-72 h-72 rounded-full bg-[#2196F3]/12 blur-3xl"
        />

        <div className="relative grid grid-cols-1 lg:grid-cols-12 gap-8 items-center">
          {/* Left Hero Copy */}
          <motion.div
            initial={{ opacity: 0, y: 18 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.55, ease: EASE_SMOOTH }}
            className="lg:col-span-7 space-y-5"
          >
            <div className="inline-flex items-center gap-2 rounded-full bg-[#EFF6FF] text-[#0F172A] border border-[#BFDBFE] px-3.5 py-1 text-xs font-semibold">
              <span className="status-dot w-2 h-2 rounded-full bg-[#2196F3]" />
              Clinical Decision Support System · Berbasis Machine Learning
            </div>

            <h1 className="font-display text-3xl sm:text-4xl lg:text-[2.75rem] font-bold tracking-tight text-[#0F172A] leading-[1.16]">
              Evaluasi Risiko Jantung Lebih Dini,{" "}
              <span className="text-[#1976D2]">Konsultasi Dokter</span> Lebih Siap.
            </h1>

            <p className="text-sm sm:text-base text-[#475569] leading-relaxed max-w-2xl">
              <strong>CardioCDSS</strong> membantu Anda memahami arti angka tekanan darah,
              kolesterol, keluhan dada, dan hasil EKG secara transparan menggunakan model{" "}
              <strong>SVM-RBF tervalidasi (97,1% Recall)</strong> dari 918 rekam medis klinis.
            </p>

            <div className="flex flex-wrap items-center gap-3 pt-1">
              <motion.div whileHover={{ scale: 1.03 }} whileTap={{ scale: 0.97 }}>
                <Link
                  href="/cek-risiko"
                  className="inline-flex items-center gap-2 rounded-full bg-gradient-to-r from-[#1976D2] to-[#2196F3] text-white px-6 py-3 text-sm font-semibold shadow-[0_6px_18px_rgba(25,118,210,0.28)] hover:opacity-95 transition-opacity"
                >
                  Mulai Cek Risiko Saya
                  <ArrowRight className="w-4 h-4" />
                </Link>
              </motion.div>

              <motion.div whileHover={{ scale: 1.03 }} whileTap={{ scale: 0.97 }}>
                <Link
                  href="/akurasi"
                  className="inline-flex items-center gap-2 rounded-full bg-[#F8FAFC] border border-[#E2E8F0] hover:border-[#1976D2] text-[#0F172A] px-5 py-3 text-sm font-semibold transition-colors"
                >
                  <ShieldCheck className="w-4 h-4 text-[#1976D2]" />
                  Lihat Validasi &amp; Top 4 Model
                </Link>
              </motion.div>
            </div>

            <div className="flex flex-wrap items-center gap-x-5 gap-y-2 pt-2 text-xs text-[#475569]">
              <span className="inline-flex items-center gap-1.5">
                <CheckCircle2 className="w-3.5 h-3.5 text-[#1976D2]" />
                Anti-Data-Leakage Pipeline
              </span>
              <span className="inline-flex items-center gap-1.5">
                <CheckCircle2 className="w-3.5 h-3.5 text-[#1976D2]" />
                Lulus Uji Bebas Overfitting
              </span>
              <span className="inline-flex items-center gap-1.5">
                <FileDown className="w-3.5 h-3.5 text-[#1976D2]" />
                Ringkasan Siap Cetak
              </span>
            </div>
          </motion.div>

          {/* Right Hero 3D Informative Clinical Card */}
          <motion.div
            initial={{ opacity: 0, scale: 0.95, y: 18 }}
            animate={{ opacity: 1, scale: 1, y: 0 }}
            transition={{ duration: 0.6, delay: 0.12, ease: EASE_SMOOTH }}
            className="lg:col-span-5"
          >
            <HeroModelCard3D />
          </motion.div>
        </div>
      </section>

      {/* ASYMMETRIC BENTO GRID — VISUAL CONTRAST, ZERO MONOTONY */}
      <section className="space-y-5">
        <MotionFadeIn>
          <span className="text-[11px] font-bold tracking-wider uppercase text-[#1976D2]">
            Fitur Utama CardioCDSS
          </span>
          <h2 className="font-display text-2xl sm:text-3xl font-bold text-[#0F172A] mt-0.5">
            Tiga Modul Terfokus, Dirancang Saling Melengkapi
          </h2>
        </MotionFadeIn>

        <MotionStagger className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-stretch">
          {/* FEATURED LARGE CARD (7 cols, Deep Royal-Navy Gradient + Live Mini EKG Strip) */}
          <MotionItem className="lg:col-span-7">
            <MotionHoverCard className="h-full">
              <Link
                href="/cek-risiko"
                className="group relative overflow-hidden h-full rounded-3xl p-6 sm:p-8 text-white bg-gradient-to-br from-[#0F172A] via-[#1E293B] to-[#1976D2] shadow-[0_14px_34px_rgba(15,23,42,0.22)] flex flex-col justify-between"
              >
                {/* Decorative soft glow */}
                <div
                  aria-hidden="true"
                  className="pointer-events-none absolute -top-20 -right-20 w-60 h-60 rounded-full bg-[#93C5FD]/25 blur-3xl group-hover:scale-110 transition-transform duration-500"
                />

                <div className="relative space-y-4">
                  <div className="flex items-center justify-between gap-2">
                    <span className="w-11 h-11 rounded-2xl bg-white/15 backdrop-blur-md border border-white/25 inline-flex items-center justify-center">
                      <Stethoscope className="w-5 h-5 text-white" />
                    </span>
                    <span className="text-[11px] font-bold tracking-wide uppercase px-3 py-1 rounded-full bg-white/15 border border-white/25 text-[#EFF6FF]">
                      Modul Utama · Pasien &amp; Dokter
                    </span>
                  </div>

                  <div>
                    <h3 className="font-display text-2xl sm:text-[1.65rem] font-bold leading-snug">
                      Cek Risiko &amp; Simulasi Perbaikan
                    </h3>
                    <p className="text-sm text-[#EFF6FF]/90 mt-2 leading-relaxed max-w-xl">
                      Evaluasi risiko real-time dalam mode <strong>Pemeriksaan Dasar</strong> atau{" "}
                      <strong>Surat Lab &amp; EKG Dokter</strong>, lengkap dengan grafik faktor
                      pemicu dua arah, simulasi perbaikan <em>what-if</em>, dan ringkasan siap cetak.
                    </p>
                  </div>

                  {/* Mini Stylized EKG Preview Strip */}
                  <div className="rounded-2xl bg-[#081C3A]/70 border border-[#93C5FD]/30 p-3.5 mt-2">
                    <div className="flex items-center justify-between text-[10.5px] font-mono text-[#BFDBFE] mb-1.5">
                      <span>LIVE EKG &amp; COUNTERFACTUAL AI</span>
                      <span className="inline-flex items-center gap-1.5">
                        <span className="w-1.5 h-1.5 rounded-full bg-[#93C5FD] status-dot" />
                        Real-Time
                      </span>
                    </div>
                    <svg viewBox="0 0 360 44" className="w-full h-9">
                      <path
                        d="M0 24 L45 24 L58 24 L66 10 L75 38 L84 6 L93 30 L104 24 L165 24 L178 24 L186 12 L195 36 L204 8 L213 28 L224 24 L290 24 L302 15 L312 34 L320 12 L330 24 L360 24"
                        fill="none"
                        stroke="#93C5FD"
                        strokeWidth="2.2"
                        strokeLinecap="round"
                        strokeLinejoin="round"
                        className="ekg-trace"
                      />
                    </svg>
                  </div>
                </div>

                <div className="relative mt-6 pt-4 border-t border-white/15 flex flex-wrap items-center justify-between gap-3">
                  <div className="flex flex-wrap gap-1.5 text-[11px] font-medium text-[#E2E8F0]">
                    <span className="px-2.5 py-0.5 rounded-full bg-white/10">Risk Gauge</span>
                    <span className="px-2.5 py-0.5 rounded-full bg-white/10">What-If</span>
                    <span className="px-2.5 py-0.5 rounded-full bg-white/10">Radar Chart</span>
                  </div>
                  <span className="inline-flex items-center gap-1.5 rounded-full bg-white text-[#0F172A] px-4 py-2 text-xs font-bold shadow-sm group-hover:bg-[#EFF6FF] transition-colors">
                    Buka Cek Risiko
                    <ArrowRight className="w-3.5 h-3.5 group-hover:translate-x-1 transition-transform" />
                  </span>
                </div>
              </Link>
            </MotionHoverCard>
          </MotionItem>

          {/* RIGHT STACKED 2 CONTRASTING CARDS (5 cols) */}
          <div className="lg:col-span-5 flex flex-col gap-5">
            {/* Card 2: Soft Ice-Blue Tinted Card */}
            <MotionItem className="flex-1">
              <MotionHoverCard className="h-full">
                <Link
                  href="/data-medis"
                  className="group h-full rounded-3xl p-5 sm:p-6 bg-gradient-to-br from-[#EFF6FF] to-[#F8FAFC] border border-[#BFDBFE] hover:border-[#1976D2] shadow-[0_6px_20px_rgba(15,23,42,0.06)] flex flex-col justify-between transition-colors"
                >
                  <div>
                    <div className="flex items-center justify-between gap-2 mb-3">
                      <span className="w-10 h-10 rounded-xl bg-white text-[#1976D2] border border-[#E2E8F0] group-hover:bg-[#1976D2] group-hover:text-white inline-flex items-center justify-center transition-colors shadow-xs">
                        <BarChart3 className="w-5 h-5" />
                      </span>
                      <span className="font-mono text-[11px] font-bold px-2.5 py-0.5 rounded-full bg-white text-[#0F172A] border border-[#E2E8F0]">
                        508 Sakit · 410 Sehat
                      </span>
                    </div>

                    <h3 className="text-lg font-bold text-[#0F172A] group-hover:text-[#0F172A] transition-colors">
                      Eksplorasi 918 Rekam Medis
                    </h3>
                    <p className="text-xs sm:text-[13px] text-[#475569] mt-1.5 leading-relaxed">
                      Telusuri distribusi tekanan darah, kolesterol, detak jantung, usia, dan keluhan
                      dada dari dataset klinis Mendeley Data.
                    </p>
                  </div>

                  {/* Mini Bar Graphic + Link */}
                  <div className="mt-4 pt-3 border-t border-[#E2E8F0]/80 flex items-center justify-between">
                    <div className="flex items-end gap-1 h-5" aria-hidden="true">
                      <span className="w-2 h-2.5 rounded-t bg-[#BFDBFE]" />
                      <span className="w-2 h-4 rounded-t bg-[#42A5F5]" />
                      <span className="w-2 h-5 rounded-t bg-[#1976D2]" />
                      <span className="w-2 h-3 rounded-t bg-[#DC2626]/80" />
                    </div>
                    <span className="inline-flex items-center gap-1 text-xs font-bold text-[#0F172A]">
                      Lihat Data Medis
                      <ArrowRight className="w-3.5 h-3.5 group-hover:translate-x-1 transition-transform" />
                    </span>
                  </div>
                </Link>
              </MotionHoverCard>
            </MotionItem>

            {/* Card 3: Crisp White Card with Blue Accent Bar */}
            <MotionItem className="flex-1">
              <MotionHoverCard className="h-full">
                <Link
                  href="/akurasi"
                  className="group h-full rounded-3xl p-5 sm:p-6 bg-white border border-[#E2E8F0] hover:border-[#1976D2] shadow-[0_6px_20px_rgba(15,23,42,0.05)] flex flex-col justify-between transition-colors"
                >
                  <div>
                    <div className="flex items-center justify-between gap-2 mb-3">
                      <span className="w-10 h-10 rounded-xl bg-[#EFF6FF] text-[#1976D2] group-hover:bg-[#1976D2] group-hover:text-white inline-flex items-center justify-center transition-colors">
                        <Trophy className="w-5 h-5" />
                      </span>
                      <span className="font-mono text-[11px] font-bold px-2.5 py-0.5 rounded-full bg-[#F8FAFC] text-[#1976D2] border border-[#E2E8F0]">
                        23 Model · Top 4
                      </span>
                    </div>

                    <h3 className="text-lg font-bold text-[#0F172A] group-hover:text-[#0F172A] transition-colors">
                      Komparasi Top 4 Model &amp; Uji CSV
                    </h3>
                    <p className="text-xs sm:text-[13px] text-[#475569] mt-1.5 leading-relaxed">
                      Bandingkan SVM, KNN, Soft Voting Ensemble, dan Naive Bayes, validasi 5-Fold
                      CV, kurva evaluasi 300 DPI, hingga uji massal CSV.
                    </p>
                  </div>

                  <div className="mt-4 pt-3 border-t border-[#EFF6FF] flex items-center justify-between gap-2">
                    <div className="flex flex-wrap gap-1 text-[10px] font-mono font-semibold text-[#475569]">
                      <span className="px-2 py-0.5 rounded bg-[#EFF6FF] text-[#0F172A]">S1_SVM</span>
                      <span className="px-2 py-0.5 rounded bg-[#F8FAFC]">KNN</span>
                      <span className="px-2 py-0.5 rounded bg-[#F8FAFC]">Voting</span>
                    </div>
                    <span className="inline-flex items-center gap-1 text-xs font-bold text-[#1976D2] shrink-0">
                      Lihat Akurasi AI
                      <ArrowRight className="w-3.5 h-3.5 group-hover:translate-x-1 transition-transform" />
                    </span>
                  </div>
                </Link>
              </MotionHoverCard>
            </MotionItem>
          </div>
        </MotionStagger>
      </section>

      {/* CONNECTED STEPPER TIMELINE (Replaces repetitive 3 white boxes!) */}
      <MotionFadeIn delay={0.08}>
        <section className="rounded-3xl bg-white/80 backdrop-blur-sm border border-[#E2E8F0] p-6 sm:p-8 shadow-[0_8px_26px_rgba(15,23,42,0.04)]">
          <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-2 mb-7">
            <div>
              <span className="text-[11px] font-bold tracking-wider uppercase text-[#2196F3]">
                Alur Evaluasi Cepat
              </span>
              <h2 className="font-display text-2xl sm:text-3xl font-bold text-[#0F172A] mt-0.5">
                Tiga Langkah Menuju Konsultasi yang Terarah
              </h2>
            </div>
            <Link
              href="/cek-risiko"
              className="inline-flex items-center gap-1.5 text-xs font-bold text-[#1976D2] hover:text-[#0F172A] transition-colors"
            >
              Mulai dari Langkah 01
              <ArrowRight className="w-3.5 h-3.5" />
            </Link>
          </div>

          <div className="relative grid grid-cols-1 md:grid-cols-3 gap-7 md:gap-8">
            {/* Horizontal connecting gradient line on desktop */}
            <div
              aria-hidden="true"
              className="hidden md:block absolute top-6 left-[12%] right-[12%] h-[2px] bg-gradient-to-r from-[#BFDBFE] via-[#2196F3] to-[#0F172A]"
            />

            {JOURNEY.map(({ step, icon: Icon, title, desc, accent }) => (
              <div key={step} className="relative flex md:flex-col items-start gap-4 md:gap-3">
                <div className="relative z-10 flex items-center gap-2 shrink-0">
                  <span
                    className={`w-12 h-12 rounded-2xl bg-gradient-to-br ${accent} text-white inline-flex items-center justify-center shadow-[0_6px_16px_rgba(25,118,210,0.28)]`}
                  >
                    <Icon className="w-5 h-5" />
                  </span>
                  <span className="font-mono text-xs font-bold text-[#1976D2] bg-[#EFF6FF] border border-[#E2E8F0] px-2 py-0.5 rounded-full">
                    {step}
                  </span>
                </div>

                <div>
                  <h3 className="text-base font-bold text-[#0F172A]">{title}</h3>
                  <p className="text-xs sm:text-[13px] text-[#475569] mt-1 leading-relaxed">
                    {desc}
                  </p>
                </div>
              </div>
            ))}
          </div>
        </section>
      </MotionFadeIn>

      {/* EMERGENCY DISCLAIMER + BOTTOM CTA */}
      <MotionFadeIn delay={0.12}>
        <div className="bg-[#FFF5F5] border border-[#F8CACA] rounded-2xl p-5 sm:p-6 flex flex-col md:flex-row md:items-center justify-between gap-4">
          <div className="flex items-start gap-3">
            <AlertTriangle className="w-5 h-5 text-[#DC2626] shrink-0 mt-0.5" />
            <div className="text-xs sm:text-sm text-[#7F1D1D] leading-relaxed">
              <strong className="block text-[#991B1B] mb-0.5">
                Peringatan Medis &amp; Kondisi Darurat
              </strong>
              CardioCDSS adalah alat bantu informasi (<em>second opinion</em>) dan bukan pengganti
              diagnosis dokter. Jika mengalami nyeri dada berat &gt; 15 menit, keringat dingin, atau
              sesak mendadak, segera menuju <strong>IGD rumah sakit terdekat</strong>.
            </div>
          </div>

          <Link
            href="/cek-risiko"
            className="shrink-0 inline-flex items-center justify-center gap-2 rounded-full bg-[#0F172A] text-white px-5 py-2.5 text-xs sm:text-sm font-semibold hover:bg-[#1976D2] transition-colors"
          >
            Cek Risiko Sekarang
            <ArrowRight className="w-4 h-4" />
          </Link>
        </div>
      </MotionFadeIn>
    </div>
  );
}
