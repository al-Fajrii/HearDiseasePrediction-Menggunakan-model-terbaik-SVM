"use client";

import { useRef, useState } from "react";
import { motion, useMotionTemplate, useMotionValue, useSpring } from "framer-motion";
import { HeartPulse, RotateCw, ShieldCheck, Layers, CheckCircle2, Sparkles } from "lucide-react";
import { AnimatedCounter, EASE_SMOOTH } from "@/components/MotionPrimitives";

const PIPELINE_STEPS = [
  {
    step: "01",
    title: "Stratified Split 80:20",
    detail: "734 data latih · 184 data uji independen sebelum transformasi",
  },
  {
    step: "02",
    title: "Praproses Anti-Leakage",
    detail: "Median imputasi, IQR Winsorizing & StandardScaler murni X_train",
  },
  {
    step: "03",
    title: "Validasi 5-Fold CV (Good Fit)",
    detail: "CV F1 Val 86,95% ± 2,71% · F1 Gap hanya +0,0176",
  },
  {
    step: "04",
    title: "Threshold Klinis 0,35",
    detail: "TP 99 · TN 61 · FP 21 · FN hanya 3 dari 102 pasien sakit",
  },
];

export function HeroModelCard3D() {
  const cardRef = useRef<HTMLDivElement | null>(null);
  const [flipped, setFlipped] = useState(false);

  // Mouse-driven 3D tilt springs
  const rawRotateX = useMotionValue(0);
  const rawRotateY = useMotionValue(0);
  const glareX = useMotionValue(50);
  const glareY = useMotionValue(30);

  const rotateX = useSpring(rawRotateX, { stiffness: 180, damping: 20 });
  const rotateY = useSpring(rawRotateY, { stiffness: 180, damping: 20 });
  const glareBg = useMotionTemplate`radial-gradient(circle at ${glareX}% ${glareY}%, rgba(255,255,255,0.22) 0%, rgba(255,255,255,0.04) 42%, transparent 72%)`;

  const handleMouseMove = (e: React.MouseEvent<HTMLDivElement>) => {
    const el = cardRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    const px = (e.clientX - rect.left) / rect.width;
    const py = (e.clientY - rect.top) / rect.height;
    rawRotateY.set((px - 0.5) * 18);
    rawRotateX.set((0.5 - py) * 14);
    glareX.set(px * 100);
    glareY.set(py * 100);
  };

  const handleMouseLeave = () => {
    rawRotateX.set(0);
    rawRotateY.set(0);
    glareX.set(50);
    glareY.set(30);
  };

  return (
    <div
      ref={cardRef}
      onMouseMove={handleMouseMove}
      onMouseLeave={handleMouseLeave}
      className="relative select-none"
      style={{ perspective: "1200px" }}
    >
      {/* Soft 3D ambient floor shadow */}
      <motion.div
        aria-hidden="true"
        animate={{ scale: [0.96, 1.02, 0.96], opacity: [0.22, 0.34, 0.22] }}
        transition={{ duration: 4.8, repeat: Infinity, ease: "easeInOut" }}
        className="pointer-events-none absolute -bottom-4 inset-x-8 h-8 rounded-full bg-[#0F172A] blur-2xl"
      />

      {/* Floating + Interactive Tilt Wrapper */}
      <motion.div
        animate={{ y: [0, -7, 0] }}
        transition={{ duration: 5.2, repeat: Infinity, ease: "easeInOut" }}
        style={{
          rotateX,
          rotateY,
          transformStyle: "preserve-3d",
        }}
        className="relative"
      >
        {/* 3D Flip Container */}
        <motion.div
          animate={{ rotateY: flipped ? 180 : 0 }}
          transition={{ duration: 0.72, ease: EASE_SMOOTH }}
          style={{ transformStyle: "preserve-3d" }}
          className="relative w-full"
        >
          {/* ================= FRONT FACE (3D METRICS) ================= */}
          <div
            style={{
              backfaceVisibility: "hidden",
              WebkitBackfaceVisibility: "hidden",
              transformStyle: "preserve-3d",
            }}
            className="relative rounded-3xl p-5 sm:p-6 text-white bg-gradient-to-br from-[#0D47A1] via-[#1565C0] to-[#1E88E5] border border-white/25 shadow-[0_22px_50px_rgba(13,71,161,0.32)]"
          >
            {/* Dynamic 3D Specular Light Glare */}
            <motion.div
              aria-hidden="true"
              style={{ background: glareBg }}
              className="pointer-events-none absolute inset-0 rounded-3xl"
            />

            {/* Subtle 3D Grid Depth Texture */}
            <div
              aria-hidden="true"
              className="pointer-events-none absolute inset-0 rounded-3xl opacity-[0.09]"
              style={{
                backgroundImage:
                  "linear-gradient(to right, #ffffff 1px, transparent 1px), linear-gradient(to bottom, #ffffff 1px, transparent 1px)",
                backgroundSize: "26px 26px",
              }}
            />

            {/* Top Floating Header Layer (Z +36px) */}
            <div
              style={{ transform: "translateZ(36px)" }}
              className="relative flex items-center justify-between gap-2 mb-4"
            >
              <span className="inline-flex items-center gap-1.5 text-[10.5px] font-bold tracking-wider uppercase bg-white/15 backdrop-blur-md border border-white/30 rounded-full px-3 py-1 shadow-sm">
                <Sparkles className="w-3 h-3 text-[#FDE68A]" />
                Performa Model Aktif · S1_SVM
              </span>

              {/* 3D Pulsing Heart Core Orb — Heart Rose */}
              <div className="relative w-11 h-11 flex items-center justify-center shrink-0">
                <motion.span
                  aria-hidden="true"
                  animate={{ scale: [1, 1.38, 1], opacity: [0.55, 0, 0.55] }}
                  transition={{ duration: 2.2, repeat: Infinity, ease: "easeOut" }}
                  className="absolute inset-0 rounded-full border border-[#93C5FD]/80"
                />
                <motion.span
                  animate={{ scale: [1, 1.12, 1, 1.08, 1] }}
                  transition={{ duration: 1.8, repeat: Infinity, repeatDelay: 1.1 }}
                  className="w-9 h-9 rounded-full bg-gradient-to-br from-[#42A5F5] to-[#1976D2] border border-white/40 shadow-[0_6px_16px_rgba(25,118,210,0.42)] inline-flex items-center justify-center"
                >
                  <HeartPulse className="w-4.5 h-4.5 text-white" />
                </motion.span>
              </div>
            </div>

            {/* 4 Elevated 3D Metric Tiles (Z +26px) */}
            <div
              style={{ transform: "translateZ(26px)", transformStyle: "preserve-3d" }}
              className="relative grid grid-cols-2 gap-3"
            >
              <div className="rounded-2xl bg-white/14 backdrop-blur-md border border-white/25 p-3.5 shadow-[0_10px_24px_rgba(0,0,0,0.14)]">
                <div className="text-[11px] text-white/80 font-medium">Sensitivitas (Recall)</div>
                <div className="font-mono text-2xl sm:text-3xl font-extrabold mt-0.5 drop-shadow-xs">
                  <AnimatedCounter value={97.1} decimals={1} decimalSeparator="," suffix="%" />
                </div>
                <div className="text-[10.5px] text-[#E2E8F0] mt-0.5">Hanya 3 FN dari 102</div>
              </div>

              <div className="rounded-2xl bg-white/14 backdrop-blur-md border border-white/25 p-3.5 shadow-[0_10px_24px_rgba(0,0,0,0.14)]">
                <div className="text-[11px] text-white/80 font-medium">ROC-AUC Score</div>
                <div className="font-mono text-2xl sm:text-3xl font-extrabold mt-0.5 drop-shadow-xs">
                  <AnimatedCounter value={93.5} decimals={1} decimalSeparator="," suffix="%" />
                </div>
                <div className="text-[10.5px] text-[#E2E8F0] mt-0.5">F1-Score 89,2%</div>
              </div>

              <div className="rounded-2xl bg-white/14 backdrop-blur-md border border-white/25 p-3.5 shadow-[0_10px_24px_rgba(0,0,0,0.14)]">
                <div className="text-[11px] text-white/80 font-medium">Basis Data Klinis</div>
                <div className="font-mono text-2xl font-extrabold mt-0.5 drop-shadow-xs">
                  <AnimatedCounter value={918} duration={1.3} useGrouping />
                </div>
                <div className="text-[10.5px] text-[#E2E8F0] mt-0.5">Rekam medis unik</div>
              </div>

              <div className="rounded-2xl bg-white/14 backdrop-blur-md border border-white/25 p-3.5 shadow-[0_10px_24px_rgba(0,0,0,0.14)]">
                <div className="text-[11px] text-white/80 font-medium">Model Diuji</div>
                <div className="font-mono text-2xl font-extrabold mt-0.5 drop-shadow-xs">
                  <AnimatedCounter value={23} duration={1.0} />
                </div>
                <div className="text-[10.5px] text-[#E2E8F0] mt-0.5">3 Skenario + 5-Fold CV</div>
              </div>
            </div>

            {/* Bottom Interactive 3D Bar (Z +20px) */}
            <div
              style={{ transform: "translateZ(20px)" }}
              className="relative mt-4 flex flex-col sm:flex-row sm:items-center justify-between gap-2.5 bg-black/20 backdrop-blur-md border border-white/15 rounded-2xl px-3.5 py-2.5"
            >
              <div className="text-[11px] text-white/90 leading-snug">
                Ambang klinis <strong>0,35</strong> · minimalkan <em>False Negative</em>
              </div>
              <button
                type="button"
                onClick={() => setFlipped(true)}
                className="shrink-0 inline-flex items-center justify-center gap-1.5 rounded-full bg-white text-[#0F172A] hover:bg-[#EFF6FF] px-3 py-1.5 text-[11px] font-bold shadow-sm transition-colors cursor-pointer"
              >
                <RotateCw className="w-3 h-3" />
                Putar 3D · Pipeline
              </button>
            </div>
          </div>

          {/* ================= BACK FACE (3D PIPELINE INFO) ================= */}
          <div
            style={{
              backfaceVisibility: "hidden",
              WebkitBackfaceVisibility: "hidden",
              transform: "rotateY(180deg)",
              transformStyle: "preserve-3d",
            }}
            className="absolute inset-0 rounded-3xl p-5 sm:p-6 text-white bg-gradient-to-br from-[#0A2A5E] via-[#0F172A] to-[#1E293B] border border-white/25 shadow-[0_22px_50px_rgba(15,23,42,0.34)] flex flex-col justify-between"
          >
            <div
              style={{ transform: "translateZ(30px)" }}
              className="flex items-center justify-between gap-2"
            >
              <span className="inline-flex items-center gap-1.5 text-[10.5px] font-bold tracking-wider uppercase bg-white/12 border border-white/25 rounded-full px-3 py-1">
                <Layers className="w-3 h-3 text-[#BFDBFE]" />
                Arsitektur Pipeline ML · Anti-Leakage
              </span>
              <ShieldCheck className="w-5 h-5 text-[#BFDBFE]" />
            </div>

            <div
              style={{ transform: "translateZ(22px)" }}
              className="space-y-2 my-2"
            >
              {PIPELINE_STEPS.map((item) => (
                <div
                  key={item.step}
                  className="flex items-start gap-2.5 rounded-xl bg-white/10 border border-white/15 px-3 py-2"
                >
                  <span className="font-mono text-[11px] font-bold text-[#BFDBFE] bg-black/25 rounded-lg px-2 py-0.5 shrink-0">
                    {item.step}
                  </span>
                  <div className="min-w-0">
                    <div className="text-xs font-bold text-white leading-tight flex items-center gap-1">
                      <CheckCircle2 className="w-3 h-3 text-[#93C5FD] shrink-0" />
                      <span className="truncate">{item.title}</span>
                    </div>
                    <div className="text-[10.5px] text-white/80 leading-snug mt-0.5">
                      {item.detail}
                    </div>
                  </div>
                </div>
              ))}
            </div>

            <div
              style={{ transform: "translateZ(24px)" }}
              className="flex items-center justify-between gap-2 pt-1"
            >
              <span className="text-[10.5px] text-[#E2E8F0] font-medium">
                Arahkan kursor untuk efek 3D
              </span>
              <button
                type="button"
                onClick={() => setFlipped(false)}
                className="inline-flex items-center gap-1.5 rounded-full bg-white text-[#0A2A5E] hover:bg-[#EFF6FF] px-3.5 py-1.5 text-[11px] font-bold shadow-sm transition-colors cursor-pointer"
              >
                <RotateCw className="w-3 h-3" />
                Kembali ke Metrik
              </button>
            </div>
          </div>
        </motion.div>
      </motion.div>
    </div>
  );
}
