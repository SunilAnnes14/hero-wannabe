export interface Point {
  x: number;
  y: number;
  z: number;
}

export interface HandLandmarks {
  handedness: 'Left' | 'Right';
  landmarks: Point[];
}

/** Raw landmarks sent to POST /api/predict and POST /api/dataset/samples. */
export interface LandmarkFrame {
  aspect: number;
  hands: HandLandmarks[];
  pose: Point[] | null;
  face: Point[] | null;
}

export interface GestureConfig {
  gesture_id: string;
  display_name: string;
  actor_name: string;
  actor_title?: string;
  movie_name: string;
  movie_year?: number | null;
  gesture_description: string;
  instructions: string[];
  dialogue_text: string;
  dialogue_meaning?: string;
  dialogue_audio: string;
  /** True when the clip is a generated placeholder voice, not real film audio. */
  dialogue_audio_placeholder?: boolean;
  reference_image: string;
  model_class: string;
  confidence_threshold: number;
  cooldown_seconds?: number;
  required_frames?: number;
  accent?: string;
  detected_headline?: string;
  is_custom?: boolean;
  trained?: boolean;
}

export interface UnknownConfig {
  gesture_id: 'unknown';
  display_name: string;
  model_class: string;
  confidence_threshold: number;
  required_frames: number;
}

export interface ModelMetadata {
  model_type: string;
  trained_at: string;
  n_estimators: number;
  feature_count: number;
  classes: string[];
  synthetic_samples: number;
  real_samples_used: number;
  total_samples: number;
  holdout_size: number;
  holdout_accuracy: number;
  holdout_macro_f1: number;
  synthetic_holdout_accuracy: number | null;
  real_holdout_accuracy: number | null;
  real_holdout_n: number;
  unknown_miss_rate: number;
  unknown_false_positive_rate: number;
  per_class: Record<
    string,
    { synthetic: number; real: number; test_support: number; precision: number; recall: number; f1: number }
  >;
  real_samples_skipped_custom?: Record<string, number>;
  ignored_not_configured?: number;
  ignored_invalid?: number;
  min_custom_samples: number;
  training_seconds: number;
  notes: string;
}

export interface AppConfig {
  gestures: GestureConfig[];
  unknown: UnknownConfig;
  model: ModelMetadata | null;
  model_ready: boolean;
  classes_in_model: string[];
}

export interface ProbabilityItem {
  label: string;
  probability: number;
}

export interface Prediction {
  gesture_id: string;
  label: string;
  accepted: boolean;
  confidence: number;
  threshold: number;
  raw_label: string;
  raw_model_class: string;
  rejected_reason: 'unknown_class' | 'below_threshold' | 'not_configured' | null;
  probabilities: ProbabilityItem[];
  gesture: GestureConfig | null;
}

export interface DatasetLabelStats {
  synthetic: number;
  real: number;
  trained: boolean;
  is_custom: boolean;
  display_name?: string;
  min_required?: number;
}

export interface DatasetStats {
  real_total: number;
  synthetic_total: number;
  per_label: Record<string, DatasetLabelStats>;
  last_trained: string | null;
  classes_in_model: string[];
  min_custom_samples: number;
}

export interface LeaderboardEntry {
  id?: string;
  rank?: number;
  player_name: string;
  score: number;
  accuracy: number;
  rounds: number;
  correct: number;
  created_at?: string;
  source?: string;
}

export interface CustomGesturePayload {
  display_name: string;
  actor_name: string;
  actor_title?: string;
  movie_name?: string;
  movie_year?: number | null;
  gesture_description: string;
  instructions?: string[];
  dialogue_text?: string;
  dialogue_meaning?: string;
  confidence_threshold?: number;
}

export interface HealthResponse {
  status: string;
  model_ready: boolean;
  classes: string[];
  real_samples: number;
  synthetic_samples: number;
  feature_count: number;
}
