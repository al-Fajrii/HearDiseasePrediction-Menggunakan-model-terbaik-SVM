"use client";

interface EkgMonitorProps {
  oldpeak: number;
  stSlope: number;
  maxHr: number;
}

export function EkgMonitor({ oldpeak, stSlope, maxHr }: EkgMonitorProps) {
  const baseY = 68;
  const clamped = Math.min(4.5, Math.max(-2.5, oldpeak));
  const stShift = clamped * 7.5;
  const jY = Math.min(104, Math.max(26, baseY + stShift));

  let stEndY = jY - 10;
  let tPeakY = baseY - 21;
  let slopeTag = "Menanjak (Normal)";
  let traceCol = oldpeak < 1.0 ? "#93C5FD" : "#FBBF24";

  if (stSlope === 2) {
    stEndY = jY;
    tPeakY = baseY - 12 + stShift * 0.35;
    slopeTag = "Mendatar (Perlu Perhatian)";
    traceCol = oldpeak < 1.5 ? "#FBBF24" : "#F87171";
  } else if (stSlope === 3) {
    stEndY = Math.min(110, jY + 11);
    tPeakY = Math.min(114, stEndY + 6);
    slopeTag = "Menurun (Tanda Beban Koroner)";
    traceCol = "#F87171";
  }

  const beatPath = (x0: number) =>
    `L ${(x0 + 18).toFixed(1)} ${baseY.toFixed(1)} ` +
    `Q ${(x0 + 28).toFixed(1)} ${(baseY - 13).toFixed(1)} ${(x0 + 38).toFixed(1)} ${baseY.toFixed(1)} ` +
    `L ${(x0 + 52).toFixed(1)} ${baseY.toFixed(1)} ` +
    `L ${(x0 + 58).toFixed(1)} ${(baseY + 9).toFixed(1)} ` +
    `L ${(x0 + 66).toFixed(1)} ${(baseY - 46).toFixed(1)} ` +
    `L ${(x0 + 74).toFixed(1)} ${Math.max(baseY + 18, jY + 5).toFixed(1)} ` +
    `L ${(x0 + 80).toFixed(1)} ${jY.toFixed(1)} ` +
    `L ${(x0 + 114).toFixed(1)} ${stEndY.toFixed(1)} ` +
    `Q ${(x0 + 132).toFixed(1)} ${tPeakY.toFixed(1)} ${(x0 + 150).toFixed(1)} ${baseY.toFixed(1)} ` +
    `L ${(x0 + 185).toFixed(1)} ${baseY.toFixed(1)} `;

  const pathD = `M 8 ${baseY.toFixed(1)} ${beatPath(18)}${beatPath(235)}L 492 ${baseY.toFixed(1)}`;
  const hLines = [16, 34, 52, 70, 88, 106];
  const vLines = Array.from({ length: 19 }, (_, i) => 20 + i * 25);

  return (
    <div className="mt-3 rounded-2xl bg-[#081C3A] border border-[#1E293B] p-3 text-[#E2E8F0] shadow-inner">
      <div className="flex flex-wrap justify-between items-center gap-1.5 text-[10.5px] sm:text-[11px] font-semibold tracking-wide text-[#BFDBFE] mb-1.5 px-1">
        <span>ILUSTRASI GELOMBANG EKG · {maxHr} BPM</span>
        <span>
          ST {oldpeak >= 0 ? `+${oldpeak.toFixed(1)}` : oldpeak.toFixed(1)} mm · {slopeTag}
        </span>
      </div>
      <svg
        key={`${oldpeak}-${stSlope}`}
        viewBox="0 0 500 132"
        className="w-full h-[108px] sm:h-[118px]"
        xmlns="http://www.w3.org/2000/svg"
      >
        {hLines.map((y) => (
          <line key={`h-${y}`} x1="0" y1={y} x2="500" y2={y} stroke="#0D2D5E" strokeWidth="0.8" />
        ))}
        {vLines.map((x) => (
          <line key={`v-${x}`} x1={x} y1="0" x2={x} y2="120" stroke="#0D2D5E" strokeWidth="0.8" />
        ))}
        <line
          x1="0"
          y1={baseY}
          x2="500"
          y2={baseY}
          stroke="#42A5F5"
          strokeDasharray="4 4"
          strokeWidth="1"
        />
        <circle cx="98" cy={jY} r="3.8" fill={traceCol} />
        <circle cx="315" cy={jY} r="3.8" fill={traceCol} />
        <path
          className="ekg-trace"
          d={pathD}
          fill="none"
          stroke={traceCol}
          strokeWidth="2.6"
          strokeLinecap="round"
          strokeLinejoin="round"
        />
        <text
          x="10"
          y="128"
          fill="#BFDBFE"
          fontSize="10"
          fontFamily="monospace"
          opacity="0.9"
        >
          Titik J / Segmen ST: {oldpeak >= 0 ? `+${oldpeak.toFixed(1)}` : oldpeak.toFixed(1)} mm ({slopeTag})
        </text>
      </svg>
    </div>
  );
}
