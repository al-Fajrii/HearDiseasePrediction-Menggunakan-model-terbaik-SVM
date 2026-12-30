import { NextRequest, NextResponse } from "next/server";
import {
  batchPredictCsv,
  getBatchDemoPayload,
  getDatasetStatsPayload,
  getHealthPayload,
  getModelArenaPayload,
  predictPatientFull,
  simulateImprovementFull,
} from "@/lib/svmEngine";

export async function GET(
  _req: NextRequest,
  context: { params: Promise<{ endpoint: string }> }
) {
  const { endpoint } = await context.params;

  switch (endpoint) {
    case "health":
      return NextResponse.json(getHealthPayload());
    case "dataset-stats":
      return NextResponse.json(getDatasetStatsPayload());
    case "model-arena":
      return NextResponse.json(getModelArenaPayload());
    case "batch-demo":
      return NextResponse.json(getBatchDemoPayload());
    default:
      return NextResponse.json({ detail: `Endpoint tidak ditemukan: ${endpoint}` }, { status: 404 });
  }
}

export async function POST(
  req: NextRequest,
  context: { params: Promise<{ endpoint: string }> }
) {
  const { endpoint } = await context.params;

  try {
    if (endpoint === "predict") {
      const body = await req.json();
      return NextResponse.json(predictPatientFull(body));
    }

    if (endpoint === "simulate") {
      const body = await req.json();
      return NextResponse.json(simulateImprovementFull(body));
    }

    if (endpoint === "batch-predict") {
      const formData = await req.formData();
      const file = formData.get("file");
      if (!file || !(file instanceof File)) {
        return NextResponse.json({ detail: "File CSV tidak ditemukan." }, { status: 400 });
      }
      const csvText = await file.text();
      return NextResponse.json({ rows: batchPredictCsv(csvText) });
    }

    return NextResponse.json({ detail: `Endpoint tidak ditemukan: ${endpoint}` }, { status: 404 });
  } catch (err) {
    const message = err instanceof Error ? err.message : "Terjadi kesalahan saat memproses permintaan.";
    return NextResponse.json({ detail: message }, { status: 400 });
  }
}
