import type { DatasetStatsResponse, ModelArenaResponse } from "./clinical";

let cachedDatasetStats: DatasetStatsResponse | null = null;
let cachedModelArena: ModelArenaResponse | null = null;
let datasetPromise: Promise<DatasetStatsResponse> | null = null;
let arenaPromise: Promise<ModelArenaResponse> | null = null;

export function getCachedDatasetStats(): DatasetStatsResponse | null {
  return cachedDatasetStats;
}

export function getCachedModelArena(): ModelArenaResponse | null {
  return cachedModelArena;
}

export async function fetchDatasetStats(): Promise<DatasetStatsResponse> {
  if (cachedDatasetStats) return cachedDatasetStats;
  if (!datasetPromise) {
    datasetPromise = fetch("/api/ml/dataset-stats")
      .then((r) => {
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        return r.json();
      })
      .then((data: DatasetStatsResponse) => {
        cachedDatasetStats = data;
        return data;
      })
      .finally(() => {
        datasetPromise = null;
      });
  }
  return datasetPromise;
}

export async function fetchModelArena(): Promise<ModelArenaResponse> {
  if (cachedModelArena) return cachedModelArena;
  if (!arenaPromise) {
    arenaPromise = fetch("/api/ml/model-arena")
      .then((r) => {
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        return r.json();
      })
      .then((data: ModelArenaResponse) => {
        cachedModelArena = data;
        return data;
      })
      .finally(() => {
        arenaPromise = null;
      });
  }
  return arenaPromise;
}

export function prefetchClinicalAnalytics(): void {
  fetchDatasetStats().catch(() => {});
  fetchModelArena().catch(() => {});
}
