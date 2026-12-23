"use client";

import {
  PolarAngleAxis,
  PolarGrid,
  PolarRadiusAxis,
  Radar,
  RadarChart,
  ResponsiveContainer,
  Legend,
  Tooltip,
} from "recharts";
import type { RadarPoint } from "@/lib/clinical";

interface PatientRadarChartProps {
  data: RadarPoint[];
}

export function PatientRadarChart({ data }: PatientRadarChartProps) {
  return (
    <div className="w-full h-[310px]">
      <ResponsiveContainer width="100%" height="100%">
        <RadarChart data={data} cx="50%" cy="48%" outerRadius="70%">
          <PolarGrid stroke="#E6E0D4" />
          <PolarAngleAxis
            dataKey="metric"
            tick={{ fill: "#18221E", fontSize: 11, fontWeight: 600 }}
          />
          <PolarRadiusAxis
            angle={30}
            domain={[0, 100]}
            tick={false}
            axisLine={false}
          />
          <Radar
            name="Rata-rata Jantung Sehat"
            dataKey="healthy"
            stroke="#0E8A5F"
            strokeWidth={2}
            strokeDasharray="4 4"
            fill="#0E8A5F"
            fillOpacity={0.12}
          />
          <Radar
            name="Rata-rata Pasien Jantung"
            dataKey="sick"
            stroke="#DC2626"
            strokeWidth={2}
            strokeDasharray="6 3"
            fill="#DC2626"
            fillOpacity={0.08}
          />
          <Radar
            name="Kondisi Anda"
            dataKey="patient"
            stroke="#C99712"
            strokeWidth={3}
            fill="#C99712"
            fillOpacity={0.25}
          />
          <Tooltip
            contentStyle={{
              backgroundColor: "#FFFFFF",
              borderColor: "#E6E0D4",
              borderRadius: "12px",
              fontSize: "12px",
            }}
          />
          <Legend
            wrapperStyle={{ fontSize: "12px", paddingTop: "6px" }}
          />
        </RadarChart>
      </ResponsiveContainer>
    </div>
  );
}
