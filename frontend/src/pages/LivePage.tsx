import { useCallback, useRef, useState } from 'react';
import { useSearchParams } from 'react-router-dom';
import { AnimatePresence } from 'framer-motion';
import { Camera, LoaderCircle, RefreshCw, Square, X } from 'lucide-react';

import CameraStage from '../components/CameraStage';
import CinemaOverlay from '../components/CinemaOverlay';
import Notice from '../components/Notice';
import PageHeader from '../components/PageHeader';
import { PageTransition } from '../components/Reveal';
import { useConfig } from '../hooks/useConfig';
import { useGestureEngine, type StableEvent } from '../hooks/useGestureEngine';
import { assetUrl } from '../lib/api';
import { classLabel, pad2, percent } from '../lib/format';
import type { GestureConfig, Prediction } from '../types';

interface CueState {
  gesture: GestureConfig;
  confidence: number;
  key: number;
}

function Meter({ value, threshold, tone }: { value: number; threshold: number | null; tone: 'gold' | 'crimson' }) {
  const width = Math.max(0, Math.min(100, value * 100));
  return (
    <div
      className="relative mt-2 h-2 w-full overflow-hidden rounded-full bg-white/[0.06]"
      role="meter"
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={Math.round(width)}
      aria-label="Model confidence"
    >
      <div
        className={`h-full rounded-full transition-[width] duration-200 ${
          tone === 'gold' ? 'bg-gradient-to-r from-bronze via-gold to-goldlight' : 'bg-gradient-to-r from-crimson to-blood'
        }`}
        style={{ width: `${width}%` }}
      />
      {threshold && threshold > 0 && threshold < 1 ? (
        <span
          className="absolute top-0 h-full w-px bg-cream/75"
          style={{ left: `${threshold * 100}%` }}
          title={`Lock threshold ${Math.round(threshold * 100)}%`}
          aria-hidden="true"
        />
      ) : null}
    </div>
  );
}

function TrackPill({ label, on }: { label: string; on: boolean }) {
  return (
    <span className={`chip ${on ? 'border-gold/45 text-cream' : 'text-cream/45'}`}>
      <span className={`h-1.5 w-1.5 rounded-full ${on ? 'bg-gold' : 'bg-cream/20'}`} aria-hidden="true" />
      {label}
    </span>
  );
}

function unknownExplanation(prediction: Prediction, rawName: string | null): string {
  if (prediction.rejected_reason === 'not_configured') {
    return `The model leaned toward "${rawName ?? prediction.raw_model_class}", which is not mapped to a signature in the config.`;
  }
  if (prediction.rejected_reason === 'below_threshold') {
    return `Closest match is ${rawName ?? 'unknown'} at ${percent(prediction.confidence)}, below the ${percent(prediction.threshold)} lock for this signature. Hold the pose more cleanly or move closer to the camera.`;
  }
  return 'The model reads this pose as unknown. Check the steps for the signature you want, keep your face and hands in frame, and hold the pose steady.';
}

export default function LivePage() {
  const { config, loading: configLoading, error: configError, reload: reloadConfig } = useConfig();
  const [cue, setCue] = useState<CueState | null>(null);
  const cueOpenRef = useRef(false);
  cueOpenRef.current = cue !== null;

  const handleStable = useCallback((event: StableEvent) => {
    // Ignore new cues while one is on screen so the current line is not cut off.
    if (cueOpenRef.current) return;
    setCue({ gesture: event.gesture, confidence: event.confidence, key: Date.now() });
  }, []);

  const engine = useGestureEngine({ config, onStable: handleStable });
  const closeCue = useCallback(() => setCue(null), []);

  const [searchParams, setSearchParams] = useSearchParams();
  const targetId = searchParams.get('gesture') ?? '';

  const gestures = config?.gestures ?? [];
  const target = gestures.find((gesture) => gesture.gesture_id === targetId) ?? null;

  const selectTarget = (id: string) => {
    if (id) setSearchParams({ gesture: id }, { replace: true });
    else setSearchParams({}, { replace: true });
  };

  const {
    tracking,
    prediction,
    stableId,
    stableConfidence,
    candidateId,
    candidateCount,
    candidateRequired,
    backendOnline,
    backendError,
  } = engine.state;

  const running = engine.cameraState === 'running';
  const starting = engine.cameraState === 'starting';
  const stableGesture =
    stableId && stableId !== 'unknown' ? gestures.find((gesture) => gesture.gesture_id === stableId) ?? null : null;
  const candidateGesture =
    candidateId && candidateId !== 'unknown'
      ? gestures.find((gesture) => gesture.gesture_id === candidateId) ?? null
      : null;
  const rawName = prediction ? classLabel(prediction.raw_model_class, gestures) : null;
  const confidence = prediction?.confidence ?? 0;
  const meterThreshold = candidateGesture?.confidence_threshold ?? target?.confidence_threshold ?? null;
  const canStart = Boolean(config) && engine.modelsState === 'ready' && !starting;
  const streakDots = Math.max(2, Math.min(candidateRequired || 5, 10));

  return (
    <>
      <PageTransition>
        <PageHeader
          scene="Scene 02"
          eyebrow="Live stage"
          title={
            <>
              Take the stage.
              <br />
              <span className="gold-text shimmer-text">Hold the signature.</span>
            </>
          }
          lead="Allow the camera and strike one of the signatures. When the model agrees across five steady frames, the star, the film and the dialogue take over the screen."
        />

        <section className="mx-auto max-w-7xl px-6 pb-24 lg:px-10">
          {configError ? (
            <Notice
              tone="error"
              title="Gesture config is offline"
              className="mb-6"
              action={
                <button
                  type="button"
                  className="btn-ghost !px-3.5 !py-2 text-[11px]"
                  onClick={() => void reloadConfig()}
                >
                  <RefreshCw size={13} aria-hidden="true" /> Retry config
                </button>
              }
            >
              Live recognition needs the signature list from the local API. Start the FastAPI backend on port
              8000, then retry. ({configError})
            </Notice>
          ) : null}
          {!config && configLoading ? (
            <Notice tone="info" className="mb-6">
              <span className="inline-flex items-center gap-2">
                <LoaderCircle size={14} className="animate-spin text-gold" aria-hidden="true" /> Loading gesture
                config from the local API…
              </span>
            </Notice>
          ) : null}

          <div className="grid gap-6 lg:grid-cols-[1.55fr_1fr] lg:items-start">
            {/* ------------------------------------------------ Left: camera */}
            <div>
              <CameraStage engine={engine}>
                {target && running ? (
                  <div className="pointer-events-none absolute left-1/2 top-14 -translate-x-1/2 rounded-[2px] border border-gold/40 bg-void/80 px-3 py-1.5 text-center backdrop-blur sm:top-5">
                    <p className="text-[9px] font-bold uppercase tracking-[0.24em] text-gold">Aiming for</p>
                    <p className="font-display text-sm font-semibold text-cream">{target.display_name}</p>
                  </div>
                ) : null}
              </CameraStage>

              <div className="mt-4 flex flex-wrap items-center gap-3">
                {running ? (
                  <button type="button" className="btn-ghost" onClick={engine.stopCamera}>
                    <Square size={14} aria-hidden="true" /> Stop camera
                  </button>
                ) : (
                  <button
                    type="button"
                    className="btn-gold"
                    onClick={() => void engine.startCamera()}
                    disabled={!canStart}
                  >
                    {starting ? (
                      <>
                        <LoaderCircle size={16} className="animate-spin" aria-hidden="true" /> Starting camera…
                      </>
                    ) : (
                      <>
                        <Camera size={16} aria-hidden="true" /> Start Camera
                      </>
                    )}
                  </button>
                )}

                {engine.modelsState === 'loading' ? (
                  <span className="chip">
                    <LoaderCircle size={12} className="animate-spin text-gold" aria-hidden="true" /> Loading AI models
                  </span>
                ) : engine.modelsState === 'error' ? (
                  <button type="button" className="btn-ghost" onClick={() => void engine.retryModels()}>
                    <RefreshCw size={14} aria-hidden="true" /> Retry models
                  </button>
                ) : (
                  <span className="chip">
                    <span className="h-1.5 w-1.5 rounded-full bg-gold" aria-hidden="true" /> Models ready
                  </span>
                )}
                <span className="chip">Landmarks on device · about 10 fps</span>
              </div>

              {engine.error && engine.cameraState !== 'error' ? (
                <Notice
                  tone="error"
                  className="mt-4"
                  action={
                    <>
                      <button
                        type="button"
                        className="btn-ghost !px-3.5 !py-2 text-[11px]"
                        onClick={() => void engine.retryModels()}
                      >
                        <RefreshCw size={13} aria-hidden="true" /> Retry models
                      </button>
                      <button
                        type="button"
                        className="btn-ghost !px-3.5 !py-2 text-[11px]"
                        onClick={engine.clearError}
                      >
                        Dismiss
                      </button>
                    </>
                  }
                >
                  {engine.error}
                </Notice>
              ) : null}

              {backendOnline === false ? (
                <Notice
                  tone="error"
                  title="Prediction API is offline"
                  className="mt-4"
                  action={
                    <button
                      type="button"
                      className="btn-ghost !px-3.5 !py-2 text-[11px]"
                      onClick={() => {
                        engine.stopCamera();
                        void engine.startCamera();
                      }}
                    >
                      <RefreshCw size={13} aria-hidden="true" /> Reconnect
                    </button>
                  }
                >
                  {backendError ?? 'Start the FastAPI backend on port 8000, then reconnect.'} The camera keeps
                  running, but no readings arrive until the API answers.
                </Notice>
              ) : null}

              <div className="mt-4 flex flex-wrap gap-2">
                <TrackPill label="Face" on={tracking.face} />
                <TrackPill label="Shoulders & body" on={tracking.pose} />
                <TrackPill label={tracking.hands > 0 ? `Hands · ${tracking.hands}` : 'Hands'} on={tracking.hands > 0} />
                <span className="chip">
                  {running ? (tracking.person ? 'Person in frame' : 'No person in frame') : 'Camera off'}
                </span>
              </div>
            </div>

            {/* -------------------------------------------- Right: reading */}
            <div className="flex flex-col gap-5">
              <section className="glass-strong relative overflow-hidden rounded-[4px] p-5 sm:p-6">
                <div className="flex items-center justify-between gap-3">
                  <p className="eyebrow">The reading</p>
                  <span className="chip">
                    {!running
                      ? 'Camera off'
                      : stableGesture
                        ? 'Locked in'
                        : candidateGesture
                          ? 'Confirming'
                          : prediction
                            ? 'Searching'
                            : 'Reading'}
                  </span>
                </div>

                <div className="mt-5 min-h-[118px]">
                  {!running ? (
                    <>
                      <h2 className="poster-title text-4xl text-cream/90">Curtain down.</h2>
                      <p className="mt-2 text-sm leading-relaxed text-cream/65">
                        Start the camera and step into the frame. Face, shoulders and at least one hand should be
                        visible for the best reading.
                      </p>
                    </>
                  ) : stableGesture ? (
                    <>
                      <p className="eyebrow text-[10px] text-gold/90">
                        {stableGesture.actor_title ?? 'Star'} · {stableGesture.movie_name}
                      </p>
                      <h2 className="poster-title gold-text shimmer-text mt-1.5 text-5xl leading-[0.92]">
                        {stableGesture.display_name}
                      </h2>
                      <p className="mt-2 text-sm text-cream/70">
                        {stableGesture.actor_name} · locked at {percent(stableConfidence)} confidence
                      </p>
                      <p className="mt-2 text-xs leading-relaxed text-muted">
                        Dialogue cued. Relax the pose, wait for the {stableGesture.cooldown_seconds ?? 10}s
                        cooldown, then hold it again to replay.
                      </p>
                    </>
                  ) : candidateGesture ? (
                    <>
                      <p className="eyebrow text-[10px] text-gold/90">Reading a signature…</p>
                      <h2 className="poster-title mt-1.5 text-5xl leading-[0.92] text-cream">
                        {candidateGesture.display_name}
                      </h2>
                      <p className="mt-2 text-sm text-cream/70">
                        Hold steady — {Math.min(candidateCount, candidateRequired)} of {candidateRequired} frames
                        agreed.
                      </p>
                    </>
                  ) : prediction ? (
                    <>
                      <h2 className="poster-title text-4xl leading-[0.95] text-cream/90">No clear signature.</h2>
                      <p className="mt-2 text-sm leading-relaxed text-cream/70">
                        {unknownExplanation(prediction, rawName)}
                      </p>
                    </>
                  ) : (
                    <>
                      <h2 className="poster-title text-4xl leading-[0.95] text-cream/90">Reading the frame…</h2>
                      <p className="mt-2 text-sm leading-relaxed text-cream/65">
                        {tracking.person
                          ? 'The first prediction is on its way from the local model.'
                          : 'No person detected yet. Step back until your face, shoulders and hands are in view.'}
                      </p>
                    </>
                  )}
                </div>

                <div className="mt-5 border-t border-gold/10 pt-4">
                  <div className="flex items-end justify-between gap-3">
                    <div>
                      <p className="text-[10px] font-bold uppercase tracking-[0.2em] text-muted">
                        Model confidence
                      </p>
                      <p className="mt-1 font-poster text-3xl leading-none text-goldlight">
                        {running && prediction ? percent(confidence) : '—'}
                      </p>
                    </div>
                    <p className="text-right text-[11px] leading-relaxed text-muted">
                      {prediction ? (
                        <>
                          Raw read: <span className="text-cream/80">{rawName}</span>
                        </>
                      ) : (
                        'Raw read: —'
                      )}
                      <br />
                      {meterThreshold ? <>Locks at {percent(meterThreshold)}</> : 'Threshold: —'}
                    </p>
                  </div>

                  <Meter
                    value={running && prediction ? confidence : 0}
                    threshold={meterThreshold}
                    tone={prediction && prediction.accepted ? 'gold' : 'crimson'}
                  />

                  <div className="mt-2.5 flex items-center justify-between gap-3 text-[11px] text-muted">
                    <span>Candidate streak</span>
                    {running && candidateId ? (
                      <span className="flex items-center gap-1.5">
                        {Array.from({ length: streakDots }).map((_, index) => (
                          <span
                            key={index}
                            className={`h-1.5 w-4 rounded-full ${
                              candidateId === 'unknown'
                                ? 'bg-blood/60'
                                : index < candidateCount
                                  ? 'bg-gold'
                                  : 'bg-white/10'
                            }`}
                            aria-hidden="true"
                          />
                        ))}
                        <span className="ml-1 tabular-nums text-cream/70">
                          {candidateId === 'unknown'
                            ? 'unknown'
                            : `${Math.min(candidateCount, candidateRequired)}/${candidateRequired}`}
                        </span>
                      </span>
                    ) : (
                      <span className="tabular-nums">{running ? '0 / —' : '—'}</span>
                    )}
                  </div>
                </div>

                {running && prediction && prediction.probabilities.length > 0 ? (
                  <div className="mt-4 border-t border-gold/10 pt-4">
                    <p className="text-[10px] font-bold uppercase tracking-[0.2em] text-muted">
                      Class probabilities
                    </p>
                    <ul className="mt-3 space-y-2">
                      {prediction.probabilities.map((item) => (
                        <li key={item.label} className="grid grid-cols-[1fr_auto] items-center gap-x-3 gap-y-1 text-xs">
                          <span
                            className={
                              item.label === prediction.raw_model_class
                                ? 'font-semibold text-cream'
                                : 'text-cream/60'
                            }
                          >
                            {classLabel(item.label, gestures)}
                          </span>
                          <span className="tabular-nums text-goldlight/90">
                            {Math.round(item.probability * 100)}%
                          </span>
                          <span className="col-span-2 h-1 overflow-hidden rounded-full bg-white/[0.05]">
                            <span
                              className={`block h-full rounded-full ${
                                item.label === prediction.raw_model_class
                                  ? 'bg-gradient-to-r from-bronze to-gold'
                                  : 'bg-cream/20'
                              }`}
                              style={{ width: `${Math.max(2, item.probability * 100)}%` }}
                            />
                          </span>
                        </li>
                      ))}
                    </ul>
                  </div>
                ) : null}
              </section>

              <section className="rounded-[4px] border border-gold/15 bg-coal/60 p-5">
                <p className="eyebrow text-[10px] text-muted">Aim for</p>
                {gestures.length > 0 ? (
                  <div className="mt-3 flex flex-wrap gap-2">
                    <button
                      type="button"
                      onClick={() => selectTarget('')}
                      className={`inline-flex min-h-[44px] items-center rounded-full border px-3 py-2.5 text-[11px] font-semibold transition ${
                        target
                          ? 'border-gold/20 bg-void/50 text-cream/65 hover:border-gold/50 hover:text-cream'
                          : 'border-gold/70 bg-gold/15 text-goldlight'
                      }`}
                    >
                      Any signature
                    </button>
                    {gestures.map((gesture) => (
                      <button
                        key={gesture.gesture_id}
                        type="button"
                        onClick={() => selectTarget(gesture.gesture_id)}
                        className={`inline-flex min-h-[44px] items-center rounded-full border px-3 py-2.5 text-[11px] font-semibold transition ${
                          target?.gesture_id === gesture.gesture_id
                            ? 'border-gold/70 bg-gold/15 text-goldlight'
                            : 'border-gold/20 bg-void/50 text-cream/65 hover:border-gold/50 hover:text-cream'
                        }`}
                      >
                        {gesture.display_name}
                      </button>
                    ))}
                  </div>
                ) : (
                  <p className="mt-2 text-sm text-muted">
                    {configError ? 'Signatures appear here when the API is connected.' : 'Loading signatures…'}
                  </p>
                )}
                {!target ? (
                  <p className="mt-3 text-xs leading-relaxed text-muted">
                    Pick a signature to see its steps beside the camera. Recognition runs for every trained
                    signature either way.
                  </p>
                ) : null}
              </section>

              {target ? (
                <section className="overflow-hidden rounded-[4px] border border-gold/20 bg-coal">
                  <div className="relative aspect-[16/9] overflow-hidden bg-[#0b0908]">
                    <img
                      src={assetUrl(target.reference_image)}
                      alt={`${target.display_name} pose reference`}
                      className="h-full w-full object-contain"
                    />
                    <div
                      className="absolute inset-0 bg-gradient-to-t from-void via-void/25 to-transparent"
                      aria-hidden="true"
                    />
                    <button
                      type="button"
                      onClick={() => selectTarget('')}
                      className="absolute right-3 top-3 grid h-8 w-8 place-items-center rounded-full border border-gold/30 bg-void/70 text-cream transition hover:border-gold hover:text-goldlight"
                      aria-label="Clear target"
                    >
                      <X size={15} />
                    </button>
                    <div className="absolute inset-x-4 bottom-3">
                      <p className="text-[9px] font-bold uppercase tracking-[0.24em] text-gold">
                        {target.actor_title ?? 'Star'} · {target.movie_name}
                      </p>
                      <p className="poster-title text-3xl text-cream">{target.display_name}</p>
                    </div>
                  </div>
                  <ol className="space-y-2.5 p-4 text-[13px] leading-relaxed text-cream/80">
                    {target.instructions.map((step, index) => (
                      <li key={index} className="flex gap-3">
                        <span className="font-poster text-base leading-none text-gold">{pad2(index + 1)}</span>
                        <span>{step}</span>
                      </li>
                    ))}
                  </ol>
                  <div className="flex flex-wrap items-center justify-between gap-2 border-t border-gold/10 px-4 py-3 text-[11px] text-muted">
                    <span>
                      Lock at {percent(target.confidence_threshold)} · {target.required_frames ?? 5} frames
                    </span>
                    <span>Cooldown {target.cooldown_seconds ?? 10}s</span>
                  </div>
                </section>
              ) : null}
            </div>
          </div>
        </section>
      </PageTransition>

      <AnimatePresence>
        {cue ? (
          <CinemaOverlay key={cue.key} gesture={cue.gesture} confidence={cue.confidence} onClose={closeCue} />
        ) : null}
      </AnimatePresence>
    </>
  );
}
