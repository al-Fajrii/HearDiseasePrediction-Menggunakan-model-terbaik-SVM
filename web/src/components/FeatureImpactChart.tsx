"use client";

import type { FeatureImpact } from "@/lib/clinical";

interface FeatureImpactChartProps {
  impacts: FeatureImpact[];
}

export function FeatureImpactChart({ impacts }: FeatureImpactChartProps) {
  const maxAbs = Math.max(5, ...impacts.map((i) => i.abs_delta));

  return (
    <div className="bg-white border border-[#E2E8F0] rounded-2xl p-4 sm:p-5 shadow-[0_6px_20px_rgba(15,23,42,0.04)]">
      <div className="flex flex-wrap justify-between items-center gap-2 pb-3 mb-3 border-b border-[#EFF6FF]">
        <h3 className="text-[11px] font-bold tracking-wider uppercase text-[#475569]">
          Faktor yang Mempengaruhi Risiko Anda
        </h3>
        <div className="flex items-center gap-3.5 text-[11px] sm:text-xs font-semibold text-[#475569]">
          <span className="inline-flex items-center gap-1.5">
            <span className="w-2.5 h-2.5 rounded-full bg-[#DC2626]" />
            Menaikkan risiko
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="w-2.5 h-2.5 rounded-full bg-[#059669]" />
            Menjaga tetap sehat
          </span>
        </div>
      </div>

      <div className="space-y-3.5">
        {impacts.map((item) => {
          const isPositive = item.delta_pct >= 0;
          const widthPct = Math.min(98, Math.max(6, (item.abs_delta / maxAbs) * 96));

          return (
            <div
              key={item.column}
              className="flex flex-col sm:grid sm:grid-cols-[minmax(130px,1.1fr)_1.4fr_58px] sm:items-center gap-1.5 sm:gap-3"
            >
              {/* Mobile header row with delta on right; desktop left column */}
              <div className="flex items-baseline justify-between gap-2 sm:block min-w-0">
                <div className="min-w-0">
                  <div className="text-[13px] font-semibold text-[#0F172A] truncate">
                    {item.feature}
                  </div>
                  <div className="text-[11px] text-[#475569] truncate">
                    {item.patient_value}
                  </div>
                </div>
                <span
                  className={`sm:hidden text-xs font-bold tabular-nums shrink-0 ${
                    isPositive ? "text-[#DC2626]" : "text-[#059669]"
                  }`}
                >
                  {isPositive ? `+${item.delta_pct.toFixed(1)}%` : `${item.delta_pct.toFixed(1)}%`}
                </span>
              </div>

              {/* Bidirectional progress bar */}
              <div className="flex items-center h-6 bg-[#F8FAFC] rounded-full px-1 border border-[#F1F5F9]">
                <div className="flex-1 flex justify-end pr-1">
                  {!isPositive && (
                    <div
                      className="h-3 rounded-l-full bg-gradient-to-l from-[#059669] to-[#10B981] transition-all duration-300"
                      style={{ width: `${widthPct}%` }}
                    />
                  )}
                </div>
                <div className="w-[2px] h-4 bg-[#CBD5E1] shrink-0 rounded-full" />
                <div className="flex-1 flex justify-start pl-1">
                  {isPositive && (
                    <div
                      className="h-3 rounded-r-full bg-gradient-to-r from-[#DC2626] to-[#F87171] transition-all duration-300"
                      style={{ width: `${widthPct}%` }}
                    />
                  )}
                </div>
              </div>

              {/* Desktop delta column */}
              <div
                className={`hidden sm:block text-right text-xs font-bold tabular-nums ${
                  isPositive ? "text-[#DC2626]" : "text-[#059669]"
                }`}
              >
                {isPositive ? `+${item.delta_pct.toFixed(1)}%` : `${item.delta_pct.toFixed(1)}%`}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
