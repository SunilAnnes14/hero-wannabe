import { useCallback, useEffect, useRef, useState } from 'react';
import {
  FaceLandmarker,
  FilesetResolver,
  HandLandmarker,
  PoseLandmarker,
} from '@mediapipe/tasks-vision';

import { api } from '../lib/api';
import { drawOverlay, type OverlayInput } from '../lib/overlay';
import { GestureSmoother } from '../lib/smoother';
import type { AppConfig, GestureConfig, HandLandmarks, LandmarkFrame, Point, Prediction } from '../types';

const WASM_PATH = '/mediapipe/wasm';
const MODEL_PATHS = {
  hand: '/models/hand_landmarker.task',
  pose: '/models/pose_landmarker_lite.task',
  face: '/models/face_landmarker.task',
};

/** FaceMesh key indices sent to the backend, in the order expected by ml/features.py. */
const FACE_KEYS = [33, 263, 133, 362, 159, 145, 386, 374, 1, 168, 152, 10, 61, 291, 13, 14, 234, 454];

export type CameraState = 'idle' | 'starting' | 'running' | 'error';
export type ModelsState = 'loading' | 'ready' | 'error';

interface Landmarkers {
  hands: HandLandmarker;
  pose: PoseLandmarker;
  face: FaceLandmarker;
}

export interface TrackingInfo {
  face: boolean;
  pose: boolean;
  hands: number;
  /** True when at least one landmark group is visible. */
  person: boolean;
  guidance: string;
}

export interface EngineState {
  tracking: TrackingInfo;
  prediction: Prediction | null;
  stableId: string | null;
  stableConfidence: number;
  candidateId: string | null;
  candidateCount: number;
  candidateRequired: number;
  backendOnline: boolean | null;
  backendError: string | null;
}

export interface StableEvent {
  gesture: GestureConfig;
  confidence: number;
}

interface UseGestureEngineOptions {
  config: AppConfig | null;
  /** Called once when a gesture becomes stable and its cooldown has elapsed. */
  onStable?: (event: StableEvent) => void;
  /** Optional global cooldown override in milliseconds (used by Challenge Mode). */
  cooldownMsOverride?: number;
}

const IDLE_GUIDANCE = 'Camera is off. Press Start Camera to begin.';

const INITIAL_STATE: EngineState = {
  tracking: { face: false, pose: false, hands: 0, person: false, guidance: IDLE_GUIDANCE },
  prediction: null,
  stableId: null,
  stableConfidence: 0,
  candidateId: null,
  candidateCount: 0,
  candidateRequired: 5,
  backendOnline: null,
  backendError: null,
};

function closeLandmarkers(lm: Landmarkers | null): void {
  if (!lm) return;
  try {
    lm.hands.close();
  } catch {
    /* ignore */
  }
  try {
    lm.pose.close();
  } catch {
    /* ignore */
  }
  try {
    lm.face.close();
  } catch {
    /* ignore */
  }
}

async function createLandmarkers(): Promise<Landmarkers> {
  const fileset = await FilesetResolver.forVisionTasks(WASM_PATH);

  const build = async (delegate: 'GPU' | 'CPU'): Promise<Landmarkers> => {
    let hands: HandLandmarker | null = null;
    let pose: PoseLandmarker | null = null;
    let face: FaceLandmarker | null = null;
    try {
      hands = await HandLandmarker.createFromOptions(fileset, {
        baseOptions: { modelAssetPath: MODEL_PATHS.hand, delegate },
        runningMode: 'VIDEO',
        numHands: 2,
        minHandDetectionConfidence: 0.5,
        minHandPresenceConfidence: 0.5,
        minTrackingConfidence: 0.5,
      });
      pose = await PoseLandmarker.createFromOptions(fileset, {
        baseOptions: { modelAssetPath: MODEL_PATHS.pose, delegate },
        runningMode: 'VIDEO',
        numPoses: 1,
        minPoseDetectionConfidence: 0.5,
        minPosePresenceConfidence: 0.5,
        minTrackingConfidence: 0.5,
      });
      face = await FaceLandmarker.createFromOptions(fileset, {
        baseOptions: { modelAssetPath: MODEL_PATHS.face, delegate },
        runningMode: 'VIDEO',
        numFaces: 1,
        minFaceDetectionConfidence: 0.5,
        minFacePresenceConfidence: 0.5,
        minTrackingConfidence: 0.5,
        outputFaceBlendshapes: false,
        outputFacialTransformationMatrixes: false,
      });
      return { hands, pose, face };
    } catch (error) {
      try {
        hands?.close();
      } catch {
        /* ignore */
      }
      try {
        pose?.close();
      } catch {
        /* ignore */
      }
      try {
        face?.close();
      } catch {
        /* ignore */
      }
      throw error;
    }
  };

  try {
    return await build('GPU');
  } catch (gpuError) {
    console.warn('[KOLLYWOOD AI] GPU delegate unavailable, falling back to CPU.', gpuError);
    return build('CPU');
  }
}

function toPoint(p: { x?: number; y?: number; z?: number } | undefined): Point {
  return {
    x: Number.isFinite(p?.x) ? Number(p?.x) : 0,
    y: Number.isFinite(p?.y) ? Number(p?.y) : 0,
    z: Number.isFinite(p?.z) ? Number(p?.z) : 0,
  };
}

type HandResult = ReturnType<HandLandmarker['detectForVideo']>;
type PoseResult = ReturnType<PoseLandmarker['detectForVideo']>;
type FaceResult = ReturnType<FaceLandmarker['detectForVideo']>;

function extractFrame(handRes: HandResult, poseRes: PoseResult, faceRes: FaceResult, aspect: number): LandmarkFrame {
  const hands: HandLandmarks[] = [];
  const used = new Set<'Left' | 'Right'>();
  const rawHands = handRes?.landmarks ?? [];
  for (let i = 0; i < rawHands.length; i += 1) {
    const landmarks = rawHands[i];
    if (!landmarks || landmarks.length !== 21) continue;
    const categories = handRes.handedness?.[i] ?? [];
    let bestLabel: 'Left' | 'Right' | null = null;
    let bestScore = -1;
    for (const category of categories) {
      const name = category.categoryName;
      if ((name === 'Left' || name === 'Right') && category.score > bestScore) {
        bestLabel = name;
        bestScore = category.score;
      }
    }
    if (!bestLabel || used.has(bestLabel)) {
      // Fall back to an unused slot so the hand is not dropped.
      bestLabel = used.has('Left') ? (used.has('Right') ? null : 'Right') : 'Left';
    }
    if (!bestLabel) continue;
    used.add(bestLabel);
    hands.push({ handedness: bestLabel, landmarks: landmarks.map((p) => toPoint(p)) });
  }

  const poseRaw = poseRes?.landmarks?.[0];
  const pose = poseRaw && poseRaw.length === 33 ? poseRaw.map((p) => toPoint(p)) : null;

  const faceRaw = faceRes?.faceLandmarks?.[0];
  let face: Point[] | null = null;
  if (faceRaw && faceRaw.length > Math.max(...FACE_KEYS)) {
    face = FACE_KEYS.map((index) => toPoint(faceRaw[index]));
  }

  return { aspect, hands, pose, face };
}

function buildTracking(frame: LandmarkFrame): TrackingInfo {
  const face = frame.face !== null;
  const pose = frame.pose !== null;
  const hands = frame.hands.length;
  const person = face || pose || hands > 0;
  let guidance: string;
  if (!person) {
    guidance = 'Step into the frame so the camera can see your face, shoulders and hands.';
  } else if (face && pose && hands > 0) {
    guidance = 'Tracking locked. Hold the pose steady.';
  } else if (face && pose) {
    guidance = 'Face and shoulders tracked. Raise a hand for the mudra or eye circle.';
  } else if (face && !pose) {
    guidance = hands > 0
      ? 'Hand tracked. Step back so both shoulders and elbows are visible.'
      : 'Step back so your shoulders and upper body are visible.';
  } else if (!face && pose) {
    guidance = 'Show your full face to the camera for the eye-circle and neck-tilt gestures.';
  } else {
    guidance = 'Only a hand is visible. Step back and show your face and shoulders.';
  }
  return { face, pose, hands, person, guidance };
}

function friendlyCameraError(error: unknown): string {
  const name = error instanceof DOMException ? error.name : '';
  if (name === 'NotAllowedError' || name === 'SecurityError' || name === 'PermissionDeniedError') {
    return 'Camera permission was denied. Allow camera access in the browser, then press Start Camera again.';
  }
  if (name === 'NotFoundError' || name === 'DevicesNotFoundError') {
    return 'No camera was found. Connect a webcam, check it is enabled, and try again.';
  }
  if (name === 'NotReadableError' || name === 'TrackStartError') {
    return 'The camera is busy in another app. Close that app and press Start Camera again.';
  }
  if (name === 'OverconstrainedError' || name === 'ConstraintNotSatisfiedError') {
    return 'The camera does not support the requested video settings. Try another camera.';
  }
  return 'Could not start the camera. Check browser permissions and open the app on http://localhost:5173 or HTTPS.';
}

export function useGestureEngine({ config, onStable, cooldownMsOverride }: UseGestureEngineOptions) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const latestFrameRef = useRef<LandmarkFrame | null>(null);

  const [cameraState, setCameraState] = useState<CameraState>('idle');
  const [modelsState, setModelsState] = useState<ModelsState>('loading');
  const [error, setError] = useState<string | null>(null);
  const [state, setState] = useState<EngineState>(INITIAL_STATE);

  const configRef = useRef(config);
  configRef.current = config;
  const onStableRef = useRef(onStable);
  onStableRef.current = onStable;
  const cooldownOverrideRef = useRef(cooldownMsOverride);
  cooldownOverrideRef.current = cooldownMsOverride;

  const landmarkersRef = useRef<Landmarkers | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const runningRef = useRef(false);
  const mountedRef = useRef(true);
  const modelsLoadingRef = useRef(false);
  const modelsStateRef = useRef<ModelsState>('loading');
  const cameraStateRef = useRef<CameraState>('idle');
  const rafRef = useRef<number | null>(null);
  const lastInferRef = useRef(0);
  const lastTimestampRef = useRef(0);
  const lastVideoTimeRef = useRef(-1);
  const inFlightRef = useRef(false);
  const requestSeqRef = useRef(0);
  const startAttemptRef = useRef(0);
  const smootherRef = useRef(new GestureSmoother(3));
  const lastTriggeredRef = useRef<Record<string, number>>({});
  const backendOnlineRef = useRef<boolean | null>(null);
  const backendErrorRef = useRef<string | null>(null);
  const runFrameRef = useRef<() => void>(() => undefined);

  // Recreated every render so it always sees the latest config and onStable.
  runFrameRef.current = () => {
    if (!runningRef.current) return;
    rafRef.current = requestAnimationFrame(() => runFrameRef.current());

    const video = videoRef.current;
    const lm = landmarkersRef.current;
    if (!video || !lm || video.readyState < 2 || video.videoWidth === 0) return;

    const now = performance.now();
    if (now - lastInferRef.current < 95) return; // about 10 inferences per second
    if (video.currentTime === lastVideoTimeRef.current) return;
    lastInferRef.current = now;
    lastVideoTimeRef.current = video.currentTime;

    let timestamp = Math.round(now);
    if (timestamp <= lastTimestampRef.current) timestamp = lastTimestampRef.current + 1;
    lastTimestampRef.current = timestamp;

    let handRes: HandResult;
    let poseRes: PoseResult;
    let faceRes: FaceResult;
    try {
      handRes = lm.hands.detectForVideo(video, timestamp);
      poseRes = lm.pose.detectForVideo(video, timestamp);
      faceRes = lm.face.detectForVideo(video, timestamp);
    } catch (inferError) {
      console.warn('[KOLLYWOOD AI] Landmark inference failed for a frame.', inferError);
      return;
    }

    const aspect = video.videoWidth / video.videoHeight;
    const frame = extractFrame(handRes, poseRes, faceRes, aspect);
    const tracking = buildTracking(frame);

    // Draw landmarks in raw video coordinates; CSS mirrors video and canvas together.
    const canvas = canvasRef.current;
    if (canvas) {
      if (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) {
        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;
      }
      const ctx = canvas.getContext('2d');
      if (ctx) {
        const overlay: OverlayInput = {
          hands: (handRes?.landmarks ?? []).map((landmarks) => ({ landmarks })),
          pose: poseRes?.landmarks?.[0] ?? null,
          face: faceRes?.faceLandmarks?.[0] ?? null,
        };
        drawOverlay(ctx, canvas.width, canvas.height, overlay);
      }
    }

    latestFrameRef.current = tracking.person ? frame : null;

    if (!tracking.person) {
      const sm = smootherRef.current.update(null);
      setState({
        tracking,
        prediction: null,
        stableId: sm.stableId,
        stableConfidence: sm.stableConfidence,
        candidateId: sm.candidateId,
        candidateCount: sm.candidateCount,
        candidateRequired: sm.candidateRequired,
        backendOnline: backendOnlineRef.current,
        backendError: backendErrorRef.current,
      });
      return;
    }

    if (inFlightRef.current) return;
    inFlightRef.current = true;
    const reqId = (requestSeqRef.current += 1);

    api
      .predict(frame)
      .then((prediction) => {
        if (!runningRef.current || reqId !== requestSeqRef.current) return;
        backendOnlineRef.current = true;
        backendErrorRef.current = null;

        const cfg = configRef.current;
        const isKnown =
          prediction.accepted && prediction.gesture_id !== 'unknown' && prediction.confidence >= prediction.threshold;
        const gestureCfg = isKnown ? cfg?.gestures.find((g) => g.gesture_id === prediction.gesture_id) : undefined;

        const sm = smootherRef.current.update({
          gestureId: isKnown ? prediction.gesture_id : 'unknown',
          confidence: prediction.confidence,
          threshold: isKnown ? prediction.threshold : 0,
          requiredFrames: isKnown ? gestureCfg?.required_frames ?? 5 : cfg?.unknown.required_frames ?? 4,
        });

        if (sm.emitted && sm.emitted.gestureId !== 'unknown') {
          const gesture = cfg?.gestures.find((g) => g.gesture_id === sm.emitted?.gestureId);
          if (gesture) {
            const cooldownMs =
              cooldownOverrideRef.current ?? Math.max(0, gesture.cooldown_seconds ?? 10) * 1000;
            const last = lastTriggeredRef.current[gesture.gesture_id] ?? -Infinity;
            const elapsed = performance.now() - last;
            if (elapsed >= cooldownMs) {
              lastTriggeredRef.current[gesture.gesture_id] = performance.now();
              onStableRef.current?.({ gesture, confidence: sm.emitted.confidence });
            }
          }
        }

        setState({
          tracking,
          prediction,
          stableId: sm.stableId,
          stableConfidence: sm.stableConfidence,
          candidateId: sm.candidateId,
          candidateCount: sm.candidateCount,
          candidateRequired: sm.candidateRequired,
          backendOnline: true,
          backendError: null,
        });
      })
      .catch((apiError: unknown) => {
        if (!runningRef.current || reqId !== requestSeqRef.current) return;
        backendOnlineRef.current = false;
        const message = apiError instanceof Error ? apiError.message : 'Prediction API unavailable.';
        backendErrorRef.current = message;
        const sm = smootherRef.current.update(null);
        setState({
          tracking,
          prediction: null,
          stableId: sm.stableId,
          stableConfidence: sm.stableConfidence,
          candidateId: sm.candidateId,
          candidateCount: sm.candidateCount,
          candidateRequired: sm.candidateRequired,
          backendOnline: false,
          backendError: message,
        });
      })
      .finally(() => {
        if (reqId === requestSeqRef.current) inFlightRef.current = false;
      });
  };

  const stopCamera = useCallback(() => {
    startAttemptRef.current += 1;
    runningRef.current = false;
    requestSeqRef.current += 1;
    inFlightRef.current = false;
    if (rafRef.current !== null) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }
    const video = videoRef.current;
    if (video) {
      video.srcObject = null;
    }
    smootherRef.current.reset();
    lastTriggeredRef.current = {};
    latestFrameRef.current = null;
    lastVideoTimeRef.current = -1;
    backendOnlineRef.current = null;
    backendErrorRef.current = null;
    const canvas = canvasRef.current;
    if (canvas) {
      const ctx = canvas.getContext('2d');
      ctx?.clearRect(0, 0, canvas.width, canvas.height);
    }
    cameraStateRef.current = 'idle';
    setCameraState('idle');
    setState({ ...INITIAL_STATE, tracking: { ...INITIAL_STATE.tracking } });
  }, []);

  const startCamera = useCallback(async () => {
    if (cameraStateRef.current === 'starting' || cameraStateRef.current === 'running') return;
    if (modelsStateRef.current !== 'ready' || !landmarkersRef.current) {
      setError(
        modelsStateRef.current === 'error'
          ? 'AI models are not loaded. Press Retry Models, then start the camera.'
          : 'AI models are still loading. Wait a moment, then press Start Camera again.',
      );
      return;
    }
    if (!navigator.mediaDevices?.getUserMedia) {
      cameraStateRef.current = 'error';
      setCameraState('error');
      setError('This browser does not support webcam access. Use a recent Chrome, Edge, Firefox or Safari.');
      return;
    }

    setError(null);
    cameraStateRef.current = 'starting';
    setCameraState('starting');
    const attempt = (startAttemptRef.current += 1);

    let stream: MediaStream | null = null;
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: {
          facingMode: 'user',
          width: { ideal: 1280 },
          height: { ideal: 720 },
          frameRate: { ideal: 30 },
        },
      });
      // The start can be cancelled (or the page unmounted) while the browser waits for permission.
      if (attempt !== startAttemptRef.current || !mountedRef.current) {
        stream.getTracks().forEach((track) => track.stop());
        return;
      }
      // Some pages mount the stage after the request starts, so give the <video> element a moment to appear.
      let video = videoRef.current;
      for (let waited = 0; !video && waited < 3000; waited += 16) {
        if (attempt !== startAttemptRef.current || !mountedRef.current) break;
        await new Promise((resolve) => window.setTimeout(resolve, 16));
        video = videoRef.current;
      }
      if (attempt !== startAttemptRef.current || !mountedRef.current) {
        stream.getTracks().forEach((track) => track.stop());
        return;
      }
      if (!video) throw new Error('Video element is not mounted.');
      streamRef.current = stream;
      video.srcObject = stream;
      await video.play();
      if (attempt !== startAttemptRef.current || !mountedRef.current) {
        stream.getTracks().forEach((track) => track.stop());
        if (streamRef.current === stream) streamRef.current = null;
        video.srcObject = null;
        return;
      }

      smootherRef.current.reset();
      lastTriggeredRef.current = {};
      requestSeqRef.current += 1;
      inFlightRef.current = false;
      lastInferRef.current = 0;
      lastTimestampRef.current = 0;
      lastVideoTimeRef.current = -1;
      backendOnlineRef.current = null;
      backendErrorRef.current = null;
      runningRef.current = true;
      cameraStateRef.current = 'running';
      setCameraState('running');
      setState({ ...INITIAL_STATE, tracking: { ...INITIAL_STATE.tracking } });
      rafRef.current = requestAnimationFrame(() => runFrameRef.current());
    } catch (cameraError) {
      if (stream) stream.getTracks().forEach((track) => track.stop());
      if (attempt !== startAttemptRef.current) return;
      console.warn('[KOLLYWOOD AI] Could not start camera.', cameraError);
      streamRef.current = null;
      const video = videoRef.current;
      if (video) video.srcObject = null;
      runningRef.current = false;
      cameraStateRef.current = 'error';
      setCameraState('error');
      setError(friendlyCameraError(cameraError));
    }
  }, []);

  const loadModels = useCallback(async () => {
    if (modelsLoadingRef.current) return;
    modelsLoadingRef.current = true;
    modelsStateRef.current = 'loading';
    setModelsState('loading');
    setError(null);
    try {
      const created = await createLandmarkers();
      if (!mountedRef.current) {
        closeLandmarkers(created);
        return;
      }
      closeLandmarkers(landmarkersRef.current);
      landmarkersRef.current = created;
      modelsStateRef.current = 'ready';
      setModelsState('ready');
    } catch (modelError) {
      console.error('[KOLLYWOOD AI] Could not load MediaPipe models.', modelError);
      if (!mountedRef.current) return;
      modelsStateRef.current = 'error';
      setModelsState('error');
      setError(
        'Could not load the MediaPipe landmarks models. Make sure frontend/public/models and public/mediapipe/wasm exist (run npm install in frontend), then press Retry Models.',
      );
    } finally {
      modelsLoadingRef.current = false;
    }
  }, []);

  useEffect(() => {
    mountedRef.current = true;
    void loadModels();
    return () => {
      mountedRef.current = false;
      startAttemptRef.current += 1;
      runningRef.current = false;
      requestSeqRef.current += 1;
      if (rafRef.current !== null) {
        cancelAnimationFrame(rafRef.current);
        rafRef.current = null;
      }
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((track) => track.stop());
        streamRef.current = null;
      }
      closeLandmarkers(landmarkersRef.current);
      landmarkersRef.current = null;
    };
  }, [loadModels]);

  const clearError = useCallback(() => setError(null), []);

  return {
    videoRef,
    canvasRef,
    latestFrameRef,
    cameraState,
    modelsState,
    error,
    state,
    startCamera,
    stopCamera,
    retryModels: loadModels,
    clearError,
  };
}

export type GestureEngine = ReturnType<typeof useGestureEngine>;
