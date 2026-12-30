"use client";

import Link from "next/link";
import { motion } from "framer-motion";
import { ArrowUp, Heart } from "lucide-react";

const TECH_STACK = [
  { name: "Next.js 16", dot: "#0F172A" },
  { name: "React 19", dot: "#0EA5E9" },
  { name: "TypeScript", dot: "#2563EB" },
  { name: "Tailwind CSS v4", dot: "#06B6D4" },
  { name: "Framer Motion", dot: "#2196F3" },
  { name: "Recharts", dot: "#1976D2" },
  { name: "Scikit-Learn · SVM-RBF", dot: "#059669" },
  { name: "Vercel Serverless", dot: "#0F172A" },
];

export function Footer() {
  const scrollToTop = () => {
    window.scrollTo({ top: 0, behavior: "smooth" });
  };

  return (
    <footer className="mt-16 sm:mt-20">
      {/* Soft gradient hairline divider */}
      <div className="h-px w-full bg-gradient-to-r from-transparent via-[#BFDBFE] to-transparent mb-8 sm:mb-10" />

      <div className="grid grid-cols-1 md:grid-cols-12 gap-8 items-start pb-8">
        {/* Left: Brand & Clinical Purpose */}
        <div className="md:col-span-6 space-y-3">
          <Link href="/" className="inline-flex items-center gap-2.5 group">
            <span className="w-8 h-8 rounded-full bg-gradient-to-br from-[#1976D2] to-[#42A5F5] text-white inline-flex items-center justify-center shadow-[0_3px_10px_rgba(25,118,210,0.25)] group-hover:scale-105 transition-transform">
              <Heart className="w-3.5 h-3.5 fill-current" />
            </span>
            <span className="font-display font-bold text-lg tracking-tight text-[#0F172A]">
              Cardio<span className="text-[#1976D2]">CDSS</span>
            </span>
          </Link>

          <p className="text-xs sm:text-[13px] text-[#475569] leading-relaxed max-w-md">
            Pendamping evaluasi risiko dini penyakit jantung koroner berbasis Machine Learning untuk
            membantu pasien menyiapkan diskusi bersama dokter.
          </p>

          <p className="text-[11px] text-[#64748B] leading-relaxed max-w-md">
            Bersifat pendukung informasi (<em>second opinion</em>) dan bukan pengganti pemeriksaan
            maupun diagnosis resmi dokter.
          </p>
        </div>

        {/* Right: Minimalist Translucent Tech Stack */}
        <div className="md:col-span-6 md:flex md:flex-col md:items-end space-y-3">
          <div className="text-[11px] font-bold tracking-wider uppercase text-[#64748B]">
            Dibangun Dengan
          </div>
          <div className="flex flex-wrap md:justify-end gap-1.5 max-w-md">
            {TECH_STACK.map((tech) => (
              <motion.span
                key={tech.name}
                whileHover={{ y: -2 }}
                transition={{ duration: 0.15 }}
                className="inline-flex items-center gap-1.5 rounded-full bg-white/70 hover:bg-white border border-[#E2E8F0]/90 px-2.5 py-1 text-[11px] font-medium text-[#334155] hover:text-[#0F172A] shadow-[0_1px_2px_rgba(15,23,42,0.03)] transition-colors"
              >
                <span
                  className="w-1.5 h-1.5 rounded-full shrink-0"
                  style={{ backgroundColor: tech.dot }}
                />
                {tech.name}
              </motion.span>
            ))}
          </div>
        </div>
      </div>

      {/* Bottom Meta Row + Back to Top */}
      <div className="pt-5 border-t border-[#E2E8F0]/80 flex flex-col sm:flex-row sm:items-center justify-between gap-3 text-[11px] text-[#64748B]">
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
          <span className="font-medium text-[#475569]">
            Muhammad Syafiq Al Fajri (A11.2024.15698)
          </span>
          <span className="hidden sm:inline opacity-40">·</span>
          <span>Universitas Dian Nuswantoro Semarang</span>
          <span className="hidden sm:inline opacity-40">·</span>
          <span>Mendeley Heart Disease (918 data, CC BY 4.0)</span>
        </div>

        <motion.button
          type="button"
          onClick={scrollToTop}
          whileHover={{ y: -2 }}
          whileTap={{ scale: 0.95 }}
          className="self-start sm:self-auto inline-flex items-center gap-1.5 text-xs font-semibold text-[#475569] hover:text-[#1976D2] transition-colors cursor-pointer"
        >
          <span>Kembali ke atas</span>
          <span className="w-6 h-6 rounded-full bg-white border border-[#E2E8F0] inline-flex items-center justify-center">
            <ArrowUp className="w-3 h-3" />
          </span>
        </motion.button>
      </div>
    </footer>
  );
}
