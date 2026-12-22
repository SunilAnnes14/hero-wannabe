import type {
  AppConfig,
  CustomGesturePayload,
  DatasetStats,
  GestureConfig,
  HealthResponse,
  LandmarkFrame,
  LeaderboardEntry,
  Prediction,
} from '../types';

const API_BASE = ((import.meta.env.VITE_API_URL as string | undefined) ?? '/api').replace(/\/+$/, '');

export class ApiError extends Error {
  status: number;

  constructor(message: string, status = 0) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
  }
}

function errorMessageFrom(data: unknown, fallback: string): string {
  if (!data || typeof data !== 'object') return fallback;
  const detail = (data as { detail?: unknown }).detail;
  if (typeof detail === 'string') return detail;
  if (Array.isArray(detail)) {
    const parts = detail
      .map((item) => {
        if (item && typeof item === 'object' && 'msg' in item) return String((item as { msg: unknown }).msg);
        return String(item);
      })
      .filter(Boolean);
    if (parts.length) return parts.join(' · ');
  }
  return fallback;
}

async function request<T>(path: string, init: RequestInit = {}, timeoutMs = 8000): Promise<T> {
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), timeoutMs);
  try {
    const response = await fetch(`${API_BASE}${path}`, {
      ...init,
      signal: controller.signal,
      headers: {
        'Content-Type': 'application/json',
        ...(init.headers ?? {}),
      },
    });
    const text = await response.text();
    let data: unknown = null;
    if (text) {
      try {
        data = JSON.parse(text);
      } catch {
        data = null;
      }
    }
    if (!response.ok) {
      throw new ApiError(errorMessageFrom(data, `Request failed (${response.status}).`), response.status);
    }
    return data as T;
  } catch (error) {
    if (error instanceof ApiError) throw error;
    if (error instanceof DOMException && error.name === 'AbortError') {
      throw new ApiError('The request timed out. Is the backend running on port 8000?', 0);
    }
    throw new ApiError('Cannot reach the KOLLYWOOD AI API. Start the FastAPI backend on port 8000.', 0);
  } finally {
    window.clearTimeout(timer);
  }
}

export const api = {
  health: () => request<HealthResponse>('/health', {}, 4000),

  config: () => request<AppConfig>('/config'),

  predict: (frame: LandmarkFrame) =>
    request<Prediction>(
      '/predict',
      { method: 'POST', body: JSON.stringify(frame) },
      4500,
    ),

  datasetStats: () => request<DatasetStats>('/dataset/stats'),

  addSamples: (label: string, samples: LandmarkFrame[], sessionId?: string) =>
    request<{ saved: number; ids: string[]; label: string }>(
      '/dataset/samples',
      {
        method: 'POST',
        body: JSON.stringify({ label, samples, session_id: sessionId ?? null }),
      },
      15000,
    ),

  train: () =>
    request<import('../types').ModelMetadata>('/train', { method: 'POST', body: '{}' }, 180000),

  addCustomGesture: (payload: CustomGesturePayload) =>
    request<GestureConfig>('/gestures/custom', { method: 'POST', body: JSON.stringify(payload) }, 10000),

  leaderboard: (limit = 50) =>
    request<{ leaderboard: LeaderboardEntry[] }>(`/leaderboard?limit=${limit}`),

  submitScore: (payload: {
    player_name: string;
    score: number;
    accuracy: number;
    rounds: number;
    correct: number;
  }) =>
    request<{ entry: LeaderboardEntry; rank: number | null; leaderboard: LeaderboardEntry[] }>(
      '/leaderboard',
      { method: 'POST', body: JSON.stringify(payload) },
      10000,
    ),
};

export function assetUrl(path: string | undefined | null): string {
  if (!path) return '';
  if (/^https?:\/\//i.test(path)) return path;
  return path.startsWith('/') ? path : `/${path}`;
}
