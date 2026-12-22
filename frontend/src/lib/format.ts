import type { GestureConfig } from '../types';

const DEFAULT_LABELS: Record<string, string> = {
  rajini_baba: 'Baba Mudra',
  ajith_dance_pose: 'Dance Pose',
  kamal_eye_circle: 'Eye Circle',
  vijay_thuppakki_neck_tilt: 'Thuppakki Neck Tilt',
  unknown: 'Unknown',
};

/** Human name for a model class or gesture id. */
export function classLabel(label: string, gestures: GestureConfig[]): string {
  if (!label) return 'Unknown';
  if (label === 'unknown') return 'Unknown';
  const match = gestures.find((g) => g.model_class === label || g.gesture_id === label);
  if (match) return match.display_name;
  return DEFAULT_LABELS[label] ?? label.replace(/_/g, ' ');
}

export function percent(value: number, digits = 0): string {
  if (!Number.isFinite(value)) return '0%';
  return `${(value * 100).toFixed(digits)}%`;
}

export function formatDate(iso?: string | null): string {
  if (!iso) return '—';
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return '—';
  return date.toLocaleDateString(undefined, { day: '2-digit', month: 'short', year: 'numeric' });
}

export function formatDateTime(iso?: string | null): string {
  if (!iso) return '—';
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return '—';
  return date.toLocaleString(undefined, {
    day: '2-digit',
    month: 'short',
    year: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  });
}

export function pad2(value: number): string {
  return String(value).padStart(2, '0');
}

/** Fixed id for a stored leaderboard entry, so React keys are stable. */
export function entryKey(entry: { id?: string; created_at?: string; player_name: string }, index: number): string {
  return entry.id ?? `${entry.created_at ?? entry.player_name}-${index}`;
}
