"use client";

import { useEffect, useRef, useState } from "react";
import { animate } from "framer-motion";
import { EASE_SMOOTH } from "@/components/MotionPrimitives";

interface RiskGaugeProps {
  probSakit: number; // 0..1
  threshold: number; // 0..1
}

export function RiskGauge({ probSakit, threshold }: RiskGaugeProps) {
  const targetPct = Math.min(100, Math.max(0, probSakit * 100));
  const thrPct = Math.min(100, Math.max(0, threshold * 100));
  const highCut = Math.max(65, thrPct + 25);

  const initialVal = targetPct >= 1 ? 1 : 0;
  const prevRef = useRef<number>(initialVal);
  const [pct, setPct] = useState<number>(initialVal);

  useEffect(() => {
    const controls = animate(prevRef.current, targetPct, {
      duration: 0.9,
      ease: EASE_SMOOTH,
      onUpdate: (latest) => setPct(latest),
      onComplete: () => {
        prevRef.current = targetPct;
        setPct(targetPct);
      },
    });
    return () => controls.stop();
  }, [targetPct]);

  const barColor =
    targetPct >= highCut ? "#DC2626" : targetPct >= thrPct ? "#D97706" : "#059669";

  // Semicircle geometry: center (140, 134), radius 96
  // Total sweep is 180°, so largeArc flag is ALWAYS 0 for any sub-arc in [0, 100].
  const cx = 140;
  const cy = 134;
  const r = 96;

  const polar = (percent: number, radius = r) => {
    const angleRad = Math.PI * (1 - percent / 100);
    return {
      x: cx + radius * Math.cos(angleRad),
      y: cy - radius * Math.sin(angleRad),
    };
  };

  const arcPath = (startPct: number, endPct: number, radius = r) => {
    const clampedEnd = Math.min(100, Math.max(startPct + 0.1, endPct));
    const start = polar(startPct, radius);
    const end = polar(clampedEnd, radius);
    return `M ${start.x.toFixed(2)} ${start.y.toFixed(2)} A ${radius} ${radius} 0 0 1 ${end.x.toFixed(2)} ${end.y.toFixed(2)}`;
  };

  const thrInner = polar(thrPct, r - 15);
  const thrOuter = polar(thrPct, r + 15);
  const valDot = polar(pct, r);

  return (
    <div className="flex flex-col items-center pt-1 pb-2">
      <p className="text-xs font-semibold text-[#475569] mb-2">
        Estimasi Tingkat Risiko Jantung Anda
      </p>
      <svg
        viewBox="0 0 280 162"
        className="w-full max-w-[300px] sm:max-w-[320px] h-auto"
        role="img"
        aria-label={`Estimasi risiko jantung ${targetPct.toFixed(1)} persen`}
      >
        {/* Background zone segments: Safe Teal, Warning Amber, High Risk Rose */}
        <path
          d={arcPath(0, thrPct)}
          fill="none"
          stroke="#D1FAE5"
          strokeWidth="22"
          strokeLinecap="butt"
        />
        <path
          d={arcPath(thrPct, highCut)}
          fill="none"
          stroke="#FEF6E0"
          strokeWidth="22"
          strokeLinecap="butt"
        />
        <path
          d={arcPath(highCut, 100)}
          fill="none"
          stroke="#FDECEC"
          strokeWidth="22"
          strokeLinecap="butt"
        />

        {/* Subtle outer rim */}
        <path
          d={arcPath(0, 100, r + 11)}
          fill="none"
          stroke="#E2E8F0"
          strokeWidth="1.2"
        />

        {/* Active value arc — smoothly sweeps from 1% up to targetPct */}
        {pct > 0.5 && (
          <path
            d={arcPath(0, pct)}
            fill="none"
            stroke={barColor}
            strokeWidth="12"
            strokeLinecap="round"
          />
        )}

        {/* Threshold marker */}
        <line
          x1={thrInner.x}
          y1={thrInner.y}
          x2={thrOuter.x}
          y2={thrOuter.y}
          stroke="#0F172A"
          strokeWidth="3"
          strokeLinecap="round"
        />

        {/* Value indicator dot */}
        <circle
          cx={valDot.x}
          cy={valDot.y}
          r="6.5"
          fill="#FFFFFF"
          stroke={barColor}
          strokeWidth="3.5"
        />

        {/* Scale labels */}
        <text x="32" y="154" fill="#64748B" fontSize="10.5" fontWeight="600" textAnchor="middle">
          0%
        </text>
        <text x={cx} y="20" fill="#64748B" fontSize="10.5" fontWeight="600" textAnchor="middle">
          50%
        </text>
        <text x="248" y="154" fill="#64748B" fontSize="10.5" fontWeight="600" textAnchor="middle">
          100%
        </text>

        {/* Big Animated Percentage */}
        <text
          x={cx}
          y="116"
          textAnchor="middle"
          fill={barColor}
          fontSize="36"
          fontWeight="800"
          className="font-mono"
        >
          {pct.toFixed(1)}%
        </text>
        <text
          x={cx}
          y="138"
          textAnchor="middle"
          fill="#475569"
          fontSize="10.5"
          fontWeight="600"
        >
          Ambang skrining: {Math.round(thrPct)}%
        </text>
      </svg>
    </div>
  );
}
