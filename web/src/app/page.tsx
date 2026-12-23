"use client";

import Link from "next/link";
import { motion } from "framer-motion";
import {
  AlertTriangle,
  ArrowRight,
  BarChart3,
  CheckCircle2,
  FileDown,
  HeartPulse,
  ShieldCheck,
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

const FEATURES = [
  {
    icon: Stethoscope,
    title: "Cek Risiko & Simulasi Perbaikan",
    desc: "Evaluasi real-time mode Dasar atau Surat Lab & EKG Dokter, lengkap dengan grafik faktor pemicu, monitor EKG, simulasi perbaikan, dan ringkasan cetak dokter.",
    href: "/cek-risiko",
    tag: "Evaluasi Pasien",
  },
  {
    icon: BarChart3,
    title: "Eksplorasi 918 Rekam Medis",
    desc: "Telusuri distribusi tekanan darah, kolesterol, detak jantung, usia, dan keluhan dada dari 918 rekam medis pasien jantung terverifikasi.",
    href: "/data-medis",
    tag: "Basis Data Klinis",
  },
  {
    icon: Trophy,
    title: "Komparasi Top 4 Model & Uji CSV",
    desc: "Transparansi pengujian 23 model ML, perbandingan Top 4 algoritma terbaik, validasi anti-overfitting 5-Fold CV, kurva evaluasi, dan uji massal CSV.",
    href: "/akurasi",
    tag: "Validasi AI",
  },
];

const JOURNEY = [
  {
    step: "01",
    title: "Masukkan Data Pemeriksaan",
    desc: "Isi keluhan dada, tekanan darah, kolesterol, gula darah, dan catatan EKG (atau coba cepat dengan 4 profil contoh).",
  },
  {
    step: "02",
    title: "Pahami Skor & Pemicu Risiko",
    desc: "Lihat estimasi risiko, faktor dominan, simulasi perbaikan gaya hidup, dan perbandingan terhadap rata-rata pasien.",
  },
  {
    step: "03",
    title: "Bawa Ringkasan ke Dokter",
    desc: "Unduh lembar ringkasan HTML siap cetak beserta daftar pertanyaan diskusi agar konsultasi bersama dokter lebih terarah.",
  },
];

export default function BerandaPage() {
  return (
    <div className="space-y-10 sm:space-y-12">
      {/* HERO SECTION */}
      <section className="relative overflow-hidden rounded-3xl bg-white border border-[#E6E0D4] p-6 sm:p-10 shadow-[0_10px_32px_rgba(24,34,30,0.05)]">
        <div className="pointer-events-none absolute -top-24 -right-24 w-72 h-72 rounded-full bg-[#0E8A5F]/8 blur-3xl" />
        <div className="pointer-events-none absolute -bottom-24 -left-24 w-72 h-72 rounded-full bg-[#C99712]/10 blur-3xl" />

        <div className="relative grid grid-cols-1 lg:grid-cols-12 gap-8 items-center">
          {/* Left Hero Copy */}
          <motion.div
            initial={{ opacity: 0, y: 18 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.55, ease: EASE_SMOOTH }}
            className="lg:col-span-7 space-y-5"
          >
            <div className="inline-flex items-center gap-2 rounded-full bg-[#E6F5EF] text-[#0A6C4A] border border-[#C6E9DC] px-3.5 py-1 text-xs font-semibold">
              <span className="status-dot w-2 h-2 rounded-full bg-[#10B981]" />
              Clinical Decision Support System · Berbasis Machine Learning
            </div>

            <h1 className="font-display text-3xl sm:text-4xl lg:text-[2.75rem] font-bold tracking-tight text-[#18221E] leading-[1.16]">
              Evaluasi Risiko Jantung Lebih Dini,{" "}
              <span className="text-[#0E8A5F]">Konsultasi Dokter</span> Lebih Siap.
            </h1>

            <p className="text-sm sm:text-base text-[#5A6760] leading-relaxed max-w-2xl">
              <strong>CardioCDSS</strong> membantu Anda memahami arti angka tekanan darah,
              kolesterol, keluhan dada, dan hasil EKG secara transparan menggunakan model{" "}
              <strong>SVM-RBF tervalidasi (97,1% Recall)</strong> dari 918 rekam medis klinis.
            </p>

            <div className="flex flex-wrap items-center gap-3 pt-1">
              <motion.div whileHover={{ scale: 1.03 }} whileTap={{ scale: 0.97 }}>
                <Link
                  href="/cek-risiko"
                  className="inline-flex items-center gap-2 rounded-full bg-gradient-to-r from-[#0E8A5F] to-[#10996B] text-white px-6 py-3 text-sm font-semibold shadow-[0_6px_18px_rgba(14,138,95,0.28)] hover:opacity-95 transition-opacity"
                >
                  Mulai Cek Risiko Saya
                  <ArrowRight className="w-4 h-4" />
                </Link>
              </motion.div>

              <motion.div whileHover={{ scale: 1.03 }} whileTap={{ scale: 0.97 }}>
                <Link
                  href="/akurasi"
                  className="inline-flex items-center gap-2 rounded-full bg-[#FAF8F3] border border-[#E6E0D4] hover:border-[#0E8A5F] text-[#18221E] px-5 py-3 text-sm font-semibold transition-colors"
                >
                  <ShieldCheck className="w-4 h-4 text-[#0E8A5F]" />
                  Lihat Validasi &amp; Top 4 Model
                </Link>
              </motion.div>
            </div>

            <div className="flex flex-wrap items-center gap-x-5 gap-y-2 pt-2 text-xs text-[#5A6760]">
              <span className="inline-flex items-center gap-1.5">
                <CheckCircle2 className="w-3.5 h-3.5 text-[#0E8A5F]" />
                Anti-Data-Leakage Pipeline
              </span>
              <span className="inline-flex items-center gap-1.5">
                <CheckCircle2 className="w-3.5 h-3.5 text-[#0E8A5F]" />
                Lulus Uji Bebas Overfitting
              </span>
              <span className="inline-flex items-center gap-1.5">
                <FileDown className="w-3.5 h-3.5 text-[#0E8A5F]" />
                Ringkasan Siap Cetak
              </span>
            </div>
          </motion.div>

          {/* Right Hero Clinical Snapshot Card */}
          <motion.div
            initial={{ opacity: 0, scale: 0.96, y: 18 }}
            animate={{ opacity: 1, scale: 1, y: 0 }}
            transition={{ duration: 0.6, delay: 0.12, ease: EASE_SMOOTH }}
            className="lg:col-span-5"
          >
            <div className="rounded-2xl p-5 sm:p-6 text-white bg-gradient-to-br from-[#0A6C4A] via-[#0E8A5F] to-[#13A874] shadow-[0_14px_34px_rgba(14,138,95,0.26)] space-y-4">
              <div className="flex items-center justify-between gap-2">
                <span className="text-[11px] font-bold tracking-wider uppercase bg-white/15 border border-white/25 rounded-full px-3 py-1">
                  Performa Model Aktif · S1_SVM
                </span>
                <HeartPulse className="w-5 h-5 text-[#A7F3D0]" />
              </div>

              <div className="grid grid-cols-2 gap-3">
                <div className="rounded-xl bg-white/12 backdrop-blur-xs border border-white/15 p-3.5">
                  <div className="text-[11px] text-white/80">Sensitivitas (Recall)</div>
                  <div className="text-2xl sm:text-3xl font-extrabold mt-0.5">97,1%</div>
                  <div className="text-[10.5px] text-[#A7F3D0] mt-0.5">Hanya 3 FN dari 102</div>
                </div>
                <div className="rounded-xl bg-white/12 backdrop-blur-xs border border-white/15 p-3.5">
                  <div className="text-[11px] text-white/80">ROC-AUC Score</div>
                  <div className="text-2xl sm:text-3xl font-extrabold mt-0.5">93,5%</div>
                  <div className="text-[10.5px] text-[#A7F3D0] mt-0.5">F1-Score 89,2%</div>
                </div>
                <div className="rounded-xl bg-white/12 backdrop-blur-xs border border-white/15 p-3.5">
                  <div className="text-[11px] text-white/80">Basis Data Klinis</div>
                  <div className="text-2xl font-extrabold mt-0.5">918</div>
                  <div className="text-[10.5px] text-[#A7F3D0] mt-0.5">Rekam medis unik</div>
                </div>
                <div className="rounded-xl bg-white/12 backdrop-blur-xs border border-white/15 p-3.5">
                  <div className="text-[11px] text-white/80">Model Diuji</div>
                  <div className="text-2xl font-extrabold mt-0.5">23</div>
                  <div className="text-[10.5px] text-[#A7F3D0] mt-0.5">3 Skenario + 5-Fold CV</div>
                </div>
              </div>

              <div className="text-[11px] text-white/85 bg-black/15 rounded-xl px-3.5 py-2.5 leading-relaxed">
                Dirancang dengan ambang skrining klinis <strong>0,35</strong> untuk meminimalkan
                risiko kasus penyakit jantung yang terlewat (<em>False Negative</em>).
              </div>
            </div>
          </motion.div>
        </div>
      </section>

      {/* FEATURES BENTO GRID */}
      <section className="space-y-5">
        <MotionFadeIn>
          <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-2">
            <div>
              <span className="text-[11px] font-bold tracking-wider uppercase text-[#0E8A5F]">
                Fitur Utama CardioCDSS
              </span>
              <h2 className="font-display text-2xl sm:text-3xl font-bold text-[#18221E] mt-0.5">
                Tiga Modul Terfokus, Tanpa Fitur Berlebih
              </h2>
            </div>
          </div>
        </MotionFadeIn>

        <MotionStagger className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
          {FEATURES.map(({ icon: Icon, title, desc, href, tag }) => (
            <MotionItem key={title}>
              <MotionHoverCard className="h-full">
                <Link
                  href={href}
                  className="group h-full bg-white border border-[#E6E0D4] hover:border-[#0E8A5F] rounded-2xl p-5 shadow-[0_6px_20px_rgba(24,34,30,0.04)] flex flex-col justify-between transition-colors"
                >
                  <div>
                    <div className="flex items-center justify-between gap-2 mb-3.5">
                      <span className="w-10 h-10 rounded-xl bg-[#E6F5EF] text-[#0E8A5F] group-hover:bg-[#0E8A5F] group-hover:text-white inline-flex items-center justify-center transition-colors">
                        <Icon className="w-5 h-5" />
                      </span>
                      <span className="text-[10.5px] font-semibold px-2.5 py-0.5 rounded-full bg-[#FAF8F3] border border-[#E6E0D4] text-[#5A6760]">
                        {tag}
                      </span>
                    </div>
                    <h3 className="text-base font-bold text-[#18221E] group-hover:text-[#0A6C4A] transition-colors">
                      {title}
                    </h3>
                    <p className="text-xs sm:text-[13px] text-[#5A6760] mt-1.5 leading-relaxed">
                      {desc}
                    </p>
                  </div>

                  <div className="mt-4 pt-3 border-t border-[#F1EFEA] inline-flex items-center gap-1 text-xs font-semibold text-[#0E8A5F]">
                    <span>Buka Fitur</span>
                    <ArrowRight className="w-3.5 h-3.5 group-hover:translate-x-1 transition-transform" />
                  </div>
                </Link>
              </MotionHoverCard>
            </MotionItem>
          ))}
        </MotionStagger>
      </section>

      {/* HOW IT WORKS — 3 STEPS */}
      <section className="space-y-5">
        <MotionFadeIn>
          <span className="text-[11px] font-bold tracking-wider uppercase text-[#C99712]">
            Alur Evaluasi Cepat
          </span>
          <h2 className="font-display text-2xl sm:text-3xl font-bold text-[#18221E] mt-0.5">
            Tiga Langkah Menuju Konsultasi yang Terarah
          </h2>
        </MotionFadeIn>

        <MotionStagger className="grid grid-cols-1 md:grid-cols-3 gap-4">
          {JOURNEY.map((item) => (
            <MotionItem key={item.step}>
              <div className="h-full bg-white border border-[#E6E0D4] rounded-2xl p-5 shadow-[0_6px_20px_rgba(24,34,30,0.04)]">
                <div className="font-display text-3xl font-bold text-[#E6E0D4] mb-2">
                  {item.step}
                </div>
                <h3 className="text-base font-bold text-[#18221E]">{item.title}</h3>
                <p className="text-xs sm:text-[13px] text-[#5A6760] mt-1.5 leading-relaxed">
                  {item.desc}
                </p>
              </div>
            </MotionItem>
          ))}
        </MotionStagger>
      </section>

      {/* EMERGENCY DISCLAIMER + BOTTOM CTA */}
      <MotionFadeIn>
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
            className="shrink-0 inline-flex items-center justify-center gap-2 rounded-full bg-[#18221E] text-white px-5 py-2.5 text-xs sm:text-sm font-semibold hover:bg-[#0E8A5F] transition-colors"
          >
            Cek Risiko Sekarang
            <ArrowRight className="w-4 h-4" />
          </Link>
        </div>
      </MotionFadeIn>
    </div>
  );
}
