import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type { FormEvent } from 'react';
import { BrainCircuit, Camera, LoaderCircle, Plus, RefreshCw, Square } from 'lucide-react';

import CameraStage from '../components/CameraStage';
import Notice from '../components/Notice';
import PageHeader from '../components/PageHeader';
import { PageTransition } from '../components/Reveal';
import { useConfig } from '../hooks/useConfig';
import { useGestureEngine } from '../hooks/useGestureEngine';
import { api } from '../lib/api';
import { classLabel, formatDate, formatDateTime, percent } from '../lib/format';
import type { DatasetStats, ModelMetadata } from '../types';

const MAX_SESSION_SAMPLES = 60;
const SAMPLE_INTERVAL_MS = 700;

interface CustomForm {
  display_name: string;
  actor_name: string;
  actor_title: string;
  movie_name: string;
  movie_year: string;
  gesture_description: string;
  instructions: string;
  dialogue_text: string;
  dialogue_meaning: string;
  confidence_threshold: number;
}

const EMPTY_FORM: CustomForm = {
  display_name: '',
  actor_name: '',
  actor_title: '',
  movie_name: '',
  movie_year: '',
  gesture_description: '',
  instructions: '',
  dialogue_text: '',
  dialogue_meaning: '',
  confidence_threshold: 0.75,
};

const FALLBACK_LABEL_OPTIONS = [
  { value: 'rajini_baba', label: 'Baba Mudra — Rajinikanth' },
  { value: 'ajith_dance_pose', label: 'Dance Pose — Ajith Kumar' },
  { value: 'kamal_eye_circle', label: 'Eye Circle — Kamal Haasan' },
  { value: 'vijay_thuppakki_neck_tilt', label: 'Thuppakki Neck Tilt — Thalapathy Vijay' },
  { value: 'unknown', label: 'Unknown — anything that is not a signature' },
];

function Counter({ value, label }: { value: string; label: string }) {
  return (
    <div className="rounded-[3px] border border-gold/15 bg-void/45 p-4">
      <p className="poster-title break-words text-3xl leading-none text-goldlight">{value}</p>
      <p className="mt-2 text-[9px] font-bold uppercase tracking-[0.2em] text-muted">{label}</p>
    </div>
  );
}

function MiniMetric({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-[3px] border border-gold/15 bg-void/45 px-3 py-2.5">
      <p className="text-[9px] font-bold uppercase tracking-[0.18em] text-muted">{label}</p>
      <p className="poster-title mt-1 text-2xl leading-none text-cream">{value}</p>
    </div>
  );
}

export default function DatasetPage() {
  const { config, error: configError, reload: reloadConfig } = useConfig();
  const engine = useGestureEngine({ config });

  // ------------------------------------------------------------- stats
  const [stats, setStats] = useState<DatasetStats | null>(null);
  const [statsLoading, setStatsLoading] = useState(true);
  const [statsError, setStatsError] = useState<string | null>(null);
  const [statsVersion, setStatsVersion] = useState(0);

  const refreshStats = useCallback(async () => {
    try {
      const next = await api.datasetStats();
      setStats(next);
      setStatsError(null);
    } catch (error) {
      setStatsError(error instanceof Error ? error.message : 'Could not load dataset stats.');
    } finally {
      setStatsLoading(false);
    }
  }, []);

  useEffect(() => {
    void refreshStats();
  }, [refreshStats, statsVersion]);

  // ----------------------------------------------------------- capture
  const [selectedLabel, setSelectedLabel] = useState('rajini_baba');
  const [capturing, setCapturing] = useState(false);
  const [sessionSaved, setSessionSaved] = useState(0);
  const sessionIdRef = useRef('');
  const sessionSavedRef = useRef(0);
  const [captureError, setCaptureError] = useState<string | null>(null);
  const [captureHint, setCaptureHint] = useState<string | null>(null);

  const labelOptions = useMemo(() => {
    if (!config) return FALLBACK_LABEL_OPTIONS;
    const options: Array<{ value: string; label: string }> = [];
    const seen = new Set<string>();
    const add = (value: string, label: string) => {
      if (value && !seen.has(value)) {
        seen.add(value);
        options.push({ value, label });
      }
    };
    for (const gesture of config.gestures) {
      const value = gesture.model_class || gesture.gesture_id;
      add(
        value,
        `${gesture.display_name} — ${gesture.actor_name}${gesture.trained === false ? ' (needs training)' : ''}`,
      );
    }
    add(config.unknown.model_class || 'unknown', 'Unknown — anything that is not a signature');
    return options;
  }, [config]);

  const selectedGesture = useMemo(
    () => (config?.gestures ?? []).find((gesture) => (gesture.model_class || gesture.gesture_id) === selectedLabel),
    [config, selectedLabel],
  );

  const minCustom = stats?.min_custom_samples ?? 5;
  const selectedDescription =
    selectedLabel === 'unknown'
      ? 'Anything that is not a signature: hands down, idle movement, ordinary head turns. This teaches the model to say no.'
      : `${selectedGesture?.gesture_description ?? 'Capture this signature from several angles, distances and both sides.'}${
          selectedGesture?.is_custom && selectedGesture.trained === false
            ? ` Needs at least ${minCustom} real samples before training can include it.`
            : ''
        }`;

  function chooseLabel(label: string) {
    setCapturing(false);
    setSelectedLabel(label);
    sessionIdRef.current = '';
    sessionSavedRef.current = 0;
    setSessionSaved(0);
    setCaptureError(null);
    setCaptureHint(null);
    setStatsVersion((value) => value + 1);
  }

  function beginCapture() {
    if (engine.cameraState !== 'running') return;
    if (!sessionIdRef.current || sessionSavedRef.current >= MAX_SESSION_SAMPLES) {
      sessionIdRef.current = `web-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 7)}`;
      sessionSavedRef.current = 0;
      setSessionSaved(0);
    }
    setCaptureError(null);
    setCaptureHint(null);
    setCapturing(true);
  }

  function stopCapture() {
    setCapturing(false);
    setCaptureHint(null);
    setStatsVersion((value) => value + 1);
  }

  // Save one landmark frame every 700 ms while capture is on.
  useEffect(() => {
    if (!capturing || engine.cameraState !== 'running') return;
    let cancelled = false;
    let busy = false;

    const tick = async () => {
      if (cancelled || busy) return;
      if (sessionSavedRef.current >= MAX_SESSION_SAMPLES) {
        setCapturing(false);
        return;
      }
      const frame = engine.latestFrameRef.current;
      if (!frame) {
        setCaptureHint('No face, body or hand in view yet. Step into the frame.');
        return;
      }
      busy = true;
      try {
        const result = await api.addSamples(selectedLabel, [frame], sessionIdRef.current || undefined);
        if (cancelled) return;
        sessionSavedRef.current += result.saved;
        setSessionSaved(sessionSavedRef.current);
        setCaptureHint(null);
        setCaptureError(null);
        if (sessionSavedRef.current % 5 === 0) setStatsVersion((value) => value + 1);
        if (sessionSavedRef.current >= MAX_SESSION_SAMPLES) {
          setCapturing(false);
          setStatsVersion((value) => value + 1);
        }
      } catch (error) {
        if (cancelled) return;
        setCaptureError(error instanceof Error ? error.message : 'Could not save the sample.');
        setCapturing(false);
        setStatsVersion((value) => value + 1);
      } finally {
        busy = false;
      }
    };

    const intervalId = window.setInterval(() => {
      void tick();
    }, SAMPLE_INTERVAL_MS);
    void tick();

    return () => {
      cancelled = true;
      window.clearInterval(intervalId);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [capturing, selectedLabel, engine.cameraState, engine.latestFrameRef]);

  // Stop capture if the camera stops or fails.
  useEffect(() => {
    if (engine.cameraState !== 'running' && capturing) {
      setCapturing(false);
      setCaptureHint(null);
      setStatsVersion((value) => value + 1);
    }
  }, [engine.cameraState, capturing]);

  // ------------------------------------------------------- custom form
  const [form, setForm] = useState<CustomForm>(EMPTY_FORM);
  const [creating, setCreating] = useState(false);
  const [formError, setFormError] = useState<string | null>(null);
  const [formSuccess, setFormSuccess] = useState<string | null>(null);

  function updateForm<K extends keyof CustomForm>(key: K, value: CustomForm[K]) {
    setForm((current) => ({ ...current, [key]: value }));
  }

  async function handleCreate(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (creating) return;
    setFormError(null);
    setFormSuccess(null);

    const displayName = form.display_name.trim();
    const actorName = form.actor_name.trim();
    const description = form.gesture_description.trim();
    if (displayName.length < 2 || actorName.length < 2 || description.length < 5) {
      setFormError('Add a display name, an actor name and a description of at least 5 characters.');
      return;
    }
    const yearText = form.movie_year.trim();
    const year = yearText ? Number(yearText) : null;
    if (year !== null && (!Number.isFinite(year) || year < 1900 || year > 2100 || !Number.isInteger(year))) {
      setFormError('Movie year must be a whole number between 1900 and 2100, or left empty.');
      return;
    }

    const instructions = form.instructions
      .split('\n')
      .map((line) => line.trim())
      .filter(Boolean);

    setCreating(true);
    try {
      const created = await api.addCustomGesture({
        display_name: displayName,
        actor_name: actorName,
        actor_title: form.actor_title.trim() || undefined,
        movie_name: form.movie_name.trim() || undefined,
        movie_year: year,
        gesture_description: description,
        instructions,
        dialogue_text: form.dialogue_text.trim() || undefined,
        dialogue_meaning: form.dialogue_meaning.trim() || undefined,
        confidence_threshold: form.confidence_threshold,
      });
      setForm(EMPTY_FORM);
      setFormSuccess(
        `"${created.display_name}" was added. Capture at least ${minCustom} samples for it in the studio, then train the model.`,
      );
      chooseLabel(created.model_class || created.gesture_id);
      await reloadConfig();
      setStatsVersion((value) => value + 1);
    } catch (error) {
      setFormError(error instanceof Error ? error.message : 'Could not create the gesture.');
    } finally {
      setCreating(false);
    }
  }

  // ---------------------------------------------------------- training
  const [training, setTraining] = useState(false);
  const [trainError, setTrainError] = useState<string | null>(null);
  const [trainResult, setTrainResult] = useState<ModelMetadata | null>(null);

  async function handleTrain() {
    if (training) return;
    if (capturing) stopCapture();
    setTraining(true);
    setTrainError(null);
    try {
      const metadata = await api.train();
      setTrainResult(metadata);
      await reloadConfig();
      await refreshStats();
    } catch (error) {
      setTrainError(error instanceof Error ? error.message : 'Training failed. Check the backend log.');
    } finally {
      setTraining(false);
    }
  }

  // ----------------------------------------------------------- derived
  const modelMeta = trainResult ?? config?.model ?? null;
  const labelRows = stats ? Object.entries(stats.per_label) : [];
  const gestures = config?.gestures ?? [];
  const running = engine.cameraState === 'running';
  const starting = engine.cameraState === 'starting';
  const skippedCustom = trainResult?.real_samples_skipped_custom ?? {};
  const skippedLabels = Object.keys(skippedCustom);

  return (
    <PageTransition>
      <PageHeader
        scene="Scene 05"
        eyebrow="Dataset collection"
        title={
          <>
            Teach the stage
            <br />
            <span className="gold-text shimmer-text">your own moves.</span>
          </>
        }
        lead="The bundled model is a synthetic bootstrap. Record real webcam samples here, add a custom signature, and retrain. Every sample is stored as landmark numbers only — no images, no video."
      />

      <section className="mx-auto max-w-7xl px-6 pb-24 lg:px-10">
        {configError ? (
          <Notice
            tone="warn"
            title="Gesture config is offline"
            className="mb-6"
            action={
              <button
                type="button"
                className="btn-ghost !px-3.5 !py-2 text-[11px]"
                onClick={() => void reloadConfig()}
              >
                <RefreshCw size={13} aria-hidden="true" /> Retry
              </button>
            }
          >
            You can still capture samples for the four base signatures and Unknown. Custom signatures and
            training status need the local API. ({configError})
          </Notice>
        ) : null}

        {engine.error && engine.cameraState !== 'error' ? (
          <Notice tone="error" className="mb-6">
            {engine.error}
          </Notice>
        ) : null}

        <div className="grid gap-8 xl:grid-cols-[1.45fr_1fr] xl:items-start">
          {/* ---------------------------------------------- Left column */}
          <div className="space-y-8">
            {/* Capture studio */}
            <section className="rounded-[4px] border border-gold/15 bg-coal/70 p-5 sm:p-6">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <p className="eyebrow flex items-center gap-2">
                  Capture studio
                  {capturing ? (
                    <span
                      className="live-dot inline-block h-1.5 w-1.5 rounded-full bg-blood text-blood"
                      aria-hidden="true"
                    />
                  ) : null}
                </p>
                <span className={`chip ${capturing ? 'border-blood/60 text-red-100' : ''}`}>
                  {capturing
                    ? `Capturing · ${sessionSaved}/${MAX_SESSION_SAMPLES}`
                    : running
                      ? 'Camera ready'
                      : 'Camera off'}
                </span>
              </div>

              <div className="mt-4 grid gap-3 sm:grid-cols-[1fr_auto] sm:items-end">
                <div>
                  <label className="field-label" htmlFor="label-select">
                    Label
                  </label>
                  <select
                    id="label-select"
                    className="field"
                    value={selectedLabel}
                    onChange={(event) => chooseLabel(event.target.value)}
                  >
                    {labelOptions.map((option) => (
                      <option key={option.value} value={option.value}>
                        {option.label}
                      </option>
                    ))}
                  </select>
                </div>
                <p className="text-xs leading-relaxed text-muted sm:max-w-[210px] sm:pb-2.5">
                  One sample every 0.7s, up to {MAX_SESSION_SAMPLES} per session. Vary the angle, distance and
                  hand side.
                </p>
              </div>
              <p className="mt-2 text-xs leading-relaxed text-cream/70">{selectedDescription}</p>

              <div className="mt-4">
                <CameraStage
                  engine={engine}
                  idleTitle="The studio is closed"
                  idleHint="Start the camera, choose a label, then capture your pose from different angles and distances."
                >
                  {capturing ? (
                    <div className="pointer-events-none absolute bottom-16 right-4 flex items-center gap-2 rounded-[2px] border border-blood/60 bg-void/85 px-3 py-1.5 backdrop-blur">
                      <span
                        className="live-dot inline-block h-2 w-2 rounded-full bg-blood text-blood"
                        aria-hidden="true"
                      />
                      <span className="text-[10px] font-bold uppercase tracking-[0.2em] text-red-100">
                        {sessionSaved}/{MAX_SESSION_SAMPLES}
                      </span>
                    </div>
                  ) : null}
                </CameraStage>
              </div>

              <div className="mt-4 flex flex-wrap items-center gap-3">
                {running ? (
                  <>
                    {capturing ? (
                      <button type="button" className="btn-red" onClick={stopCapture}>
                        <Square size={14} aria-hidden="true" /> Pause capture
                      </button>
                    ) : (
                      <button type="button" className="btn-gold" onClick={beginCapture}>
                        <Camera size={15} aria-hidden="true" />{' '}
                        {sessionSaved > 0 && sessionSaved < MAX_SESSION_SAMPLES ? 'Resume capture' : 'Start capture'}
                      </button>
                    )}
                    <button
                      type="button"
                      className="btn-ghost"
                      onClick={() => {
                        if (capturing) stopCapture();
                        engine.stopCamera();
                      }}
                    >
                      <Square size={14} aria-hidden="true" /> Stop camera
                    </button>
                  </>
                ) : (
                  <button
                    type="button"
                    className="btn-gold"
                    onClick={() => void engine.startCamera()}
                    disabled={engine.modelsState !== 'ready' || starting}
                  >
                    {starting ? (
                      <>
                        <LoaderCircle size={15} className="animate-spin" aria-hidden="true" /> Opening camera…
                      </>
                    ) : (
                      <>
                        <Camera size={15} aria-hidden="true" /> Start camera
                      </>
                    )}
                  </button>
                )}

                {engine.modelsState === 'loading' ? (
                  <span className="chip">
                    <LoaderCircle size={12} className="animate-spin text-gold" aria-hidden="true" /> Loading AI
                    models
                  </span>
                ) : null}
                {engine.modelsState === 'error' ? (
                  <button type="button" className="btn-ghost" onClick={() => void engine.retryModels()}>
                    <RefreshCw size={14} aria-hidden="true" /> Retry models
                  </button>
                ) : null}
                {!running && engine.modelsState === 'loading' ? (
                  <span className="text-xs text-muted">Camera starts once the models are ready.</span>
                ) : null}
                {sessionSaved > 0 ? (
                  <span className="text-xs text-muted">
                    Saved {sessionSaved} sample{sessionSaved === 1 ? '' : 's'} this session.
                  </span>
                ) : null}
              </div>

              {captureError ? (
                <Notice tone="error" className="mt-4">
                  {captureError}
                </Notice>
              ) : null}
              {captureHint ? (
                <Notice tone="info" className="mt-4">
                  {captureHint}
                </Notice>
              ) : null}
            </section>

            {/* Custom signature */}
            <section className="rounded-[4px] border border-gold/15 bg-coal/70 p-5 sm:p-6">
              <div className="flex flex-wrap items-start justify-between gap-3">
                <div>
                  <p className="eyebrow">Create a custom signature</p>
                  <h2 className="mt-2 font-display text-2xl font-bold text-cream">
                    Your move, your star, your line.
                  </h2>
                </div>
                <span className="chip">Needs {minCustom}+ real samples</span>
              </div>
              <p className="mt-3 text-sm leading-relaxed text-cream/70">
                Name a new gesture, then capture it in the studio above. After training it appears in the
                gallery, live stage and challenge beside the base four.
              </p>

              {formSuccess ? (
                <Notice tone="success" className="mt-4">
                  {formSuccess}
                </Notice>
              ) : null}

              <form onSubmit={handleCreate} className="mt-5 grid gap-4 sm:grid-cols-2" noValidate>
                <div>
                  <label className="field-label" htmlFor="cg-name">
                    Display name *
                  </label>
                  <input
                    id="cg-name"
                    className="field"
                    value={form.display_name}
                    onChange={(event) => updateForm('display_name', event.target.value)}
                    maxLength={40}
                    placeholder="e.g. Mass Salute"
                  />
                </div>
                <div>
                  <label className="field-label" htmlFor="cg-actor">
                    Actor name *
                  </label>
                  <input
                    id="cg-actor"
                    className="field"
                    value={form.actor_name}
                    onChange={(event) => updateForm('actor_name', event.target.value)}
                    maxLength={40}
                    placeholder="e.g. Suriya"
                  />
                </div>
                <div>
                  <label className="field-label" htmlFor="cg-title">
                    Actor title
                  </label>
                  <input
                    id="cg-title"
                    className="field"
                    value={form.actor_title}
                    onChange={(event) => updateForm('actor_title', event.target.value)}
                    maxLength={40}
                    placeholder="Optional, e.g. Star"
                  />
                </div>
                <div className="grid grid-cols-[1fr_104px] gap-3">
                  <div>
                    <label className="field-label" htmlFor="cg-movie">
                      Movie
                    </label>
                    <input
                      id="cg-movie"
                      className="field"
                      value={form.movie_name}
                      onChange={(event) => updateForm('movie_name', event.target.value)}
                      maxLength={60}
                      placeholder="Custom Moment"
                    />
                  </div>
                  <div>
                    <label className="field-label" htmlFor="cg-year">
                      Year
                    </label>
                    <input
                      id="cg-year"
                      className="field"
                      value={form.movie_year}
                      onChange={(event) => updateForm('movie_year', event.target.value)}
                      inputMode="numeric"
                      maxLength={4}
                      placeholder="2026"
                    />
                  </div>
                </div>
                <div className="sm:col-span-2">
                  <label className="field-label" htmlFor="cg-desc">
                    Gesture description *
                  </label>
                  <textarea
                    id="cg-desc"
                    className="field min-h-[84px] resize-y"
                    value={form.gesture_description}
                    onChange={(event) => updateForm('gesture_description', event.target.value)}
                    maxLength={400}
                    placeholder="Describe the pose in one or two clear sentences."
                  />
                </div>
                <div className="sm:col-span-2">
                  <label className="field-label" htmlFor="cg-steps">
                    Instructions · one step per line
                  </label>
                  <textarea
                    id="cg-steps"
                    className="field min-h-[96px] resize-y"
                    value={form.instructions}
                    onChange={(event) => updateForm('instructions', event.target.value)}
                    placeholder={'Raise your right hand.\nMake a fist with the thumb out.\nHold it beside your shoulder.'}
                  />
                </div>
                <div>
                  <label className="field-label" htmlFor="cg-dialogue">
                    Dialogue line
                  </label>
                  <input
                    id="cg-dialogue"
                    className="field"
                    value={form.dialogue_text}
                    onChange={(event) => updateForm('dialogue_text', event.target.value)}
                    maxLength={300}
                    placeholder="Custom gesture recognised!"
                  />
                </div>
                <div>
                  <label className="field-label" htmlFor="cg-meaning">
                    Line meaning
                  </label>
                  <input
                    id="cg-meaning"
                    className="field"
                    value={form.dialogue_meaning}
                    onChange={(event) => updateForm('dialogue_meaning', event.target.value)}
                    maxLength={300}
                    placeholder="Optional note"
                  />
                </div>
                <div className="sm:col-span-2">
                  <label className="field-label" htmlFor="cg-threshold">
                    Confidence threshold · {form.confidence_threshold.toFixed(2)}
                  </label>
                  <input
                    id="cg-threshold"
                    type="range"
                    min={0.5}
                    max={0.95}
                    step={0.01}
                    value={form.confidence_threshold}
                    onChange={(event) => updateForm('confidence_threshold', Number(event.target.value))}
                    className="w-full accent-[#e0aa45]"
                  />
                  <p className="mt-1 text-[11px] leading-relaxed text-muted">
                    Higher is stricter: fewer false triggers, but the pose must be held more cleanly.
                  </p>
                </div>

                {formError ? (
                  <div className="sm:col-span-2">
                    <Notice tone="error">{formError}</Notice>
                  </div>
                ) : null}

                <div className="flex flex-wrap items-center gap-3 sm:col-span-2">
                  <button type="submit" className="btn-gold" disabled={creating}>
                    {creating ? (
                      <>
                        <LoaderCircle size={15} className="animate-spin" aria-hidden="true" /> Creating…
                      </>
                    ) : (
                      <>
                        <Plus size={15} aria-hidden="true" /> Create custom gesture
                      </>
                    )}
                  </button>
                  <span className="text-xs leading-relaxed text-muted">
                    Custom signatures start with no audio clip; the dialogue shows as a cue card.
                  </span>
                </div>
              </form>
            </section>
          </div>

          {/* --------------------------------------------- Right column */}
          <aside className="space-y-8">
            {/* Dataset at a glance */}
            <section className="rounded-[4px] border border-gold/15 bg-coal/70 p-5 sm:p-6">
              <p className="eyebrow">Dataset at a glance</p>
              <div className="mt-4 grid grid-cols-2 gap-3">
                <Counter value={stats ? String(stats.real_total) : '—'} label="Real webcam samples" />
                <Counter value={stats ? String(stats.synthetic_total) : '—'} label="Synthetic bootstrap" />
                <Counter value={stats ? String(stats.classes_in_model.length) : '—'} label="Classes in model" />
                <Counter
                  value={stats ? formatDate(stats.last_trained ?? config?.model?.trained_at) : '—'}
                  label="Model trained"
                />
              </div>

              {statsError ? (
                <Notice
                  tone="error"
                  className="mt-4"
                  action={
                    <button
                      type="button"
                      className="btn-ghost !px-3.5 !py-2 text-[11px]"
                      onClick={() => setStatsVersion((value) => value + 1)}
                    >
                      <RefreshCw size={13} aria-hidden="true" /> Retry
                    </button>
                  }
                >
                  {statsError}
                </Notice>
              ) : null}

              {labelRows.length > 0 ? (
                <div className="mt-4 overflow-x-auto">
                  <table className="w-full text-left text-xs">
                    <thead>
                      <tr className="border-b border-gold/15 text-[9px] uppercase tracking-[0.16em] text-muted">
                        <th className="py-2 pr-3 font-bold">Signature</th>
                        <th className="px-2 py-2 text-right font-bold">Real</th>
                        <th className="px-2 py-2 text-right font-bold">Synth</th>
                        <th className="py-2 pl-2 text-right font-bold">Status</th>
                      </tr>
                    </thead>
                    <tbody>
                      {labelRows.map(([label, row]) => {
                        const minimum = row.min_required ?? minCustom;
                        const status = row.trained
                          ? { text: 'In model', cls: 'text-goldlight' }
                          : row.is_custom && row.real < minimum
                            ? { text: `Needs ${Math.max(0, minimum - row.real)} more`, cls: 'text-red-300' }
                            : { text: 'Not trained', cls: 'text-cream/55' };
                        return (
                          <tr key={label} className="border-b border-gold/10 last:border-b-0">
                            <td className="py-2.5 pr-3 text-cream/85">
                              {label === 'unknown'
                                ? 'Unknown'
                                : row.display_name ?? classLabel(label, gestures)}
                            </td>
                            <td className="px-2 py-2.5 text-right tabular-nums text-cream/85">{row.real}</td>
                            <td className="px-2 py-2.5 text-right tabular-nums text-muted">{row.synthetic}</td>
                            <td
                              className={`py-2.5 pl-2 text-right text-[10px] font-bold uppercase tracking-[0.1em] ${status.cls}`}
                            >
                              {status.text}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              ) : statsLoading ? (
                <p className="mt-4 flex items-center gap-2 text-xs text-muted">
                  <LoaderCircle size={13} className="animate-spin text-gold" aria-hidden="true" /> Loading
                  dataset stats…
                </p>
              ) : null}

              <p className="mt-4 text-[11px] leading-relaxed text-muted">
                Real samples are saved to backend/data/samples.jsonl. Custom signatures need at least {minCustom}{' '}
                real samples to join training; the base four always include their synthetic bootstrap.
              </p>
            </section>

            {/* Model lab */}
            <section className="rounded-[4px] border border-gold/15 bg-coal/70 p-5 sm:p-6">
              <p className="eyebrow flex items-center gap-2">
                <BrainCircuit size={14} aria-hidden="true" /> Model lab
              </p>
              <h2 className="mt-2 font-display text-xl font-bold text-cream">Retrain from the browser</h2>
              <p className="mt-2 text-sm leading-relaxed text-cream/70">
                Builds a new Random Forest from the synthetic bootstrap plus every saved webcam sample. Real
                samples are weighted 4× so your poses pull harder than the synthetic ones.
              </p>
              <div className="mt-4 flex flex-wrap gap-2">
                <span className="chip">Random Forest · 400 trees</span>
                <span className="chip">66 features</span>
                <span className="chip">Custom after {minCustom} samples</span>
              </div>

              <button
                type="button"
                className="btn-gold mt-5 w-full"
                onClick={() => void handleTrain()}
                disabled={training}
              >
                {training ? (
                  <>
                    <LoaderCircle size={15} className="animate-spin" aria-hidden="true" /> Training Random
                    Forest…
                  </>
                ) : (
                  <>
                    <BrainCircuit size={15} aria-hidden="true" /> Train model
                  </>
                )}
              </button>
              {training ? (
                <p className="mt-2 text-center text-xs text-muted">
                  This takes a few seconds. Keep this tab open. The live stage reloads the new model
                  automatically.
                </p>
              ) : null}

              {trainError ? (
                <Notice tone="error" className="mt-4">
                  {trainError}
                </Notice>
              ) : null}

              {skippedLabels.length > 0 && trainResult ? (
                <Notice tone="warn" className="mt-4">
                  Skipped custom signatures with too few samples:{' '}
                  {skippedLabels
                    .map(
                      (label) =>
                        `${classLabel(label, gestures)} (${skippedCustom[label]} saved, needs ${trainResult.min_custom_samples})`,
                    )
                    .join(', ')}
                  .
                </Notice>
              ) : null}

              {modelMeta ? (
                <div className="mt-5 border-t border-gold/10 pt-4">
                  <div className="grid grid-cols-2 gap-3">
                    <MiniMetric label="Holdout accuracy" value={percent(modelMeta.holdout_accuracy, 1)} />
                    <MiniMetric label="Macro F1" value={modelMeta.holdout_macro_f1.toFixed(3)} />
                    <MiniMetric label="Synthetic samples" value={String(modelMeta.synthetic_samples)} />
                    <MiniMetric label="Real samples used" value={String(modelMeta.real_samples_used)} />
                  </div>
                  <p className="mt-3 text-[11px] leading-relaxed text-muted">
                    Holdout accuracy is measured on held-out frames from the same mix. Synthetic frames are
                    cleaner than a real room, so treat {percent(modelMeta.holdout_accuracy, 1)} as a sanity check,
                    not proof of live accuracy. Trained {formatDateTime(modelMeta.trained_at)}.
                  </p>
                  {modelMeta.notes ? (
                    <p className="mt-2 text-[11px] leading-relaxed text-muted">{modelMeta.notes}</p>
                  ) : null}
                </div>
              ) : null}

              {trainResult ? (
                <div className="mt-4 border-t border-gold/10 pt-4">
                  <p className="text-[10px] font-bold uppercase tracking-[0.2em] text-muted">
                    Last training · per class
                  </p>
                  <ul className="mt-2.5 space-y-1.5 text-xs">
                    {Object.entries(trainResult.per_class).map(([label, row]) => (
                      <li key={label} className="flex items-center justify-between gap-3">
                        <span className="truncate text-cream/75">{classLabel(label, gestures)}</span>
                        <span className="shrink-0 tabular-nums text-muted">
                          F1 <span className="text-goldlight">{row.f1.toFixed(2)}</span> · test n{' '}
                          {row.test_support}
                        </span>
                      </li>
                    ))}
                  </ul>
                </div>
              ) : null}
            </section>
          </aside>
        </div>
      </section>
    </PageTransition>
  );
}
