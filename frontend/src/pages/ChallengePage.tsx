import { useEffect, useMemo, useRef, useState } from 'react';
import type { FormEvent } from 'react';
import { Link } from 'react-router-dom';
import { AnimatePresence, motion } from 'framer-motion';
import {
  CircleCheck,
  Crown,
  LoaderCircle,
  Play,
  RefreshCw,
  RotateCcw,
  Square,
  Target,
  Trophy,
  X,
} from 'lucide-react';

import CameraStage from '../components/CameraStage';
import Notice from '../components/Notice';
import PageHeader from '../components/PageHeader';
import { PageTransition } from '../components/Reveal';
import { useConfig } from '../hooks/useConfig';
import { useGestureEngine, type StableEvent } from '../hooks/useGestureEngine';
import { api, assetUrl } from '../lib/api';
import { pad2 } from '../lib/format';
import type { GestureConfig } from '../types';

const TOTAL_ROUNDS = 5;
const ROUND_MS = 45_000;
const WRONG_PENALTY_MS = 3_000;
const COOLDOWN_OVERRIDE_MS = 900;
const BASE_POINTS = 100;
const MAX_SPEED_BONUS = 50;
const NAME_KEY = 'kollywood_player_name';

type Phase = 'intro' | 'countdown' | 'playing' | 'feedback' | 'finished';
type ResultReason = 'correct' | 'timeout' | 'unknown';
type FeedbackKind = 'correct' | 'wrong' | 'timeout' | 'unknown';

interface RoundResult {
  gestureId: string;
  correct: boolean;
  wrongAttempts: number;
  timeLeftMs: number;
  points: number;
  reason: ResultReason;
}

interface FeedbackState {
  kind: FeedbackKind;
  title: string;
  detail: string;
}

interface RunStats {
  correct: number;
  attempts: number;
  score: number;
}

const RULES = [
  {
    title: 'Read the target card',
    text: 'Each round shows one signature. Copy the pose exactly — hand shape matters for the mudras, and the Vijay pose needs a firm neck tilt with level shoulders.',
  },
  {
    title: 'Hold it steady',
    text: 'The model needs about five agreeing frames above its confidence threshold. Half a pose or a quick flash will not lock.',
  },
  {
    title: 'Mind the clock',
    text: 'You have 45 seconds per round. A wrong signature costs 3 seconds and does not end the round, so reset and try again.',
  },
  {
    title: 'Drop the pose between rounds',
    text: 'Release your hand or head tilt while the next target loads. A pose you are still holding cannot lock a new round.',
  },
];

function Stat({ value, label }: { value: string; label: string }) {
  return (
    <div>
      <p className="text-[10px] font-bold uppercase tracking-[0.2em] text-muted">{label}</p>
      <p className="poster-title mt-1.5 text-4xl leading-none text-goldlight">{value}</p>
    </div>
  );
}

function MiniStat({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-[3px] border border-gold/15 bg-coal/60 px-3 py-2.5">
      <p className="text-[9px] font-bold uppercase tracking-[0.18em] text-muted">{label}</p>
      <p className="poster-title mt-1 text-2xl leading-none text-cream">{value}</p>
    </div>
  );
}

export default function ChallengePage() {
  const { config, error: configError, reload: reloadConfig } = useConfig();
  const pool = useMemo(() => (config?.gestures ?? []).filter((gesture) => gesture.trained !== false), [config]);

  const [phase, setPhase] = useState<Phase>('intro');
  const phaseRef = useRef<Phase>('intro');
  const [targets, setTargets] = useState<GestureConfig[]>([]);
  const targetsRef = useRef<GestureConfig[]>([]);
  const [roundIndex, setRoundIndex] = useState(0);
  const roundIndexRef = useRef(0);
  const [timeLeftMs, setTimeLeftMs] = useState(ROUND_MS);
  const deadlineRef = useRef(0);
  const wrongAttemptsRef = useRef(0);
  const [stats, setStats] = useState<RunStats>({ correct: 0, attempts: 0, score: 0 });
  const statsRef = useRef<RunStats>({ correct: 0, attempts: 0, score: 0 });
  const [results, setResults] = useState<RoundResult[]>([]);
  const resultsRef = useRef<RoundResult[]>([]);
  const [feedback, setFeedback] = useState<FeedbackState | null>(null);
  const [countdown, setCountdown] = useState(0);
  const [pendingStart, setPendingStart] = useState(false);

  const timeoutIdsRef = useRef<number[]>([]);
  const wrongFeedbackIdRef = useRef<number | null>(null);
  const audioRef = useRef<HTMLAudioElement | null>(null);

  const [playerName, setPlayerName] = useState<string>(() => {
    try {
      return window.localStorage.getItem(NAME_KEY) ?? '';
    } catch {
      return '';
    }
  });
  const [submitState, setSubmitState] = useState<'idle' | 'sending' | 'done' | 'error'>('idle');
  const [submitError, setSubmitError] = useState<string | null>(null);
  const [rank, setRank] = useState<number | null>(null);

  function setPhaseBoth(next: Phase) {
    phaseRef.current = next;
    setPhase(next);
  }

  const engine = useGestureEngine({
    config,
    cooldownMsOverride: COOLDOWN_OVERRIDE_MS,
    onStable: (event) => {
      handleStable(event);
    },
  });
  const predictionRef = useRef(engine.state.prediction);
  predictionRef.current = engine.state.prediction;

  // ------------------------------------------------------------- timers
  function clearTimeoutIds() {
    timeoutIdsRef.current.forEach((id) => window.clearTimeout(id));
    timeoutIdsRef.current = [];
    if (wrongFeedbackIdRef.current !== null) {
      window.clearTimeout(wrongFeedbackIdRef.current);
      wrongFeedbackIdRef.current = null;
    }
  }

  function schedule(fn: () => void, delay: number) {
    const id = window.setTimeout(() => {
      timeoutIdsRef.current = timeoutIdsRef.current.filter((entry) => entry !== id);
      fn();
    }, delay);
    timeoutIdsRef.current.push(id);
  }

  // -------------------------------------------------------------- audio
  function stopAudio() {
    const audio = audioRef.current;
    if (audio) {
      audio.pause();
      audio.currentTime = 0;
      audioRef.current = null;
    }
  }

  function playDialogue(gesture: GestureConfig) {
    stopAudio();
    if (!gesture.dialogue_audio) return;
    const audio = new Audio(assetUrl(gesture.dialogue_audio));
    audioRef.current = audio;
    audio.play().catch(() => undefined);
  }

  // ---------------------------------------------------------- game flow
  function pickTargets(): GestureConfig[] {
    const chosen: GestureConfig[] = [];
    for (let i = 0; i < TOTAL_ROUNDS; i += 1) {
      let pick = pool[Math.floor(Math.random() * pool.length)];
      if (pool.length > 1 && chosen[i - 1]?.gesture_id === pick.gesture_id) {
        const others = pool.filter((gesture) => gesture.gesture_id !== pick.gesture_id);
        pick = others[Math.floor(Math.random() * others.length)];
      }
      chosen.push(pick);
    }
    return chosen;
  }

  function armRound(index: number) {
    roundIndexRef.current = index;
    setRoundIndex(index);
    wrongAttemptsRef.current = 0;
    deadlineRef.current = performance.now() + ROUND_MS;
    setTimeLeftMs(ROUND_MS);
    setFeedback(null);
    setPhaseBoth('playing');
  }

  function startCountdown() {
    clearTimeoutIds();
    setFeedback(null);
    setTimeLeftMs(ROUND_MS);
    deadlineRef.current = 0;
    setPhaseBoth('countdown');
    setCountdown(3);
    schedule(() => setCountdown(2), 700);
    schedule(() => setCountdown(1), 1400);
    schedule(() => {
      setCountdown(0);
      armRound(0);
    }, 2100);
  }

  function finishGame() {
    clearTimeoutIds();
    stopAudio();
    setFeedback(null);
    setCountdown(0);
    deadlineRef.current = 0;
    setTimeLeftMs(0);
    setPhaseBoth('finished');
    engine.stopCamera();
    setSubmitState('idle');
    setSubmitError(null);
    setRank(null);
  }

  function startGame() {
    if (pool.length === 0 || engine.modelsState !== 'ready') return;
    clearTimeoutIds();
    stopAudio();
    const chosen = pickTargets();
    targetsRef.current = chosen;
    setTargets(chosen);
    resultsRef.current = [];
    setResults([]);
    statsRef.current = { correct: 0, attempts: 0, score: 0 };
    setStats({ correct: 0, attempts: 0, score: 0 });
    roundIndexRef.current = 0;
    setRoundIndex(0);
    wrongAttemptsRef.current = 0;
    deadlineRef.current = 0;
    setTimeLeftMs(ROUND_MS);
    setFeedback(null);
    setCountdown(0);
    setSubmitState('idle');
    setSubmitError(null);
    setRank(null);
    setPendingStart(true);
    void engine.startCamera();
  }

  function resetGame() {
    clearTimeoutIds();
    stopAudio();
    setPendingStart(false);
    engine.stopCamera();
    setPhaseBoth('intro');
    setFeedback(null);
    setCountdown(0);
    setTimeLeftMs(ROUND_MS);
    targetsRef.current = [];
    setTargets([]);
    resultsRef.current = [];
    setResults([]);
    statsRef.current = { correct: 0, attempts: 0, score: 0 };
    setStats({ correct: 0, attempts: 0, score: 0 });
    roundIndexRef.current = 0;
    setRoundIndex(0);
    wrongAttemptsRef.current = 0;
    deadlineRef.current = 0;
    setSubmitState('idle');
    setSubmitError(null);
    setRank(null);
  }

  function endRun() {
    if (resultsRef.current.length === 0) {
      resetGame();
      return;
    }
    finishGame();
  }

  function scheduleNext(delay: number) {
    schedule(() => {
      if (phaseRef.current !== 'feedback') return;
      const nextIndex = resultsRef.current.length;
      if (nextIndex >= TOTAL_ROUNDS) finishGame();
      else armRound(nextIndex);
    }, delay);
  }

  function handleStable(event: StableEvent) {
    if (phaseRef.current !== 'playing') return;
    const target = targetsRef.current[roundIndexRef.current];
    if (!target) return;
    const gesture = event.gesture;

    statsRef.current = { ...statsRef.current, attempts: statsRef.current.attempts + 1 };

    if (gesture.gesture_id === target.gesture_id) {
      const remaining = Math.max(0, deadlineRef.current - performance.now());
      const points = BASE_POINTS + Math.round(MAX_SPEED_BONUS * (remaining / ROUND_MS));
      statsRef.current = {
        ...statsRef.current,
        correct: statsRef.current.correct + 1,
        score: statsRef.current.score + points,
      };
      setStats({ ...statsRef.current });
      const result: RoundResult = {
        gestureId: target.gesture_id,
        correct: true,
        wrongAttempts: wrongAttemptsRef.current,
        timeLeftMs: remaining,
        points,
        reason: 'correct',
      };
      resultsRef.current = [...resultsRef.current, result];
      setResults([...resultsRef.current]);
      setTimeLeftMs(remaining);
      if (wrongFeedbackIdRef.current !== null) {
        window.clearTimeout(wrongFeedbackIdRef.current);
        wrongFeedbackIdRef.current = null;
      }
      setPhaseBoth('feedback');
      setFeedback({
        kind: 'correct',
        title: gesture.detected_headline ?? `${gesture.actor_name.toUpperCase()} DETECTED`,
        detail: `+${points} points with ${Math.ceil(remaining / 1000)}s on the clock.`,
      });
      playDialogue(target);
      scheduleNext(2600);
      return;
    }

    // Wrong signature: counts as an attempt, costs 3 seconds, round continues.
    wrongAttemptsRef.current += 1;
    deadlineRef.current -= WRONG_PENALTY_MS;
    setStats({ ...statsRef.current });
    setFeedback({
      kind: 'wrong',
      title: 'Wrong signature',
      detail: `That was ${gesture.display_name}. Find ${target.display_name}. −3 seconds.`,
    });
    if (wrongFeedbackIdRef.current !== null) window.clearTimeout(wrongFeedbackIdRef.current);
    wrongFeedbackIdRef.current = window.setTimeout(() => {
      wrongFeedbackIdRef.current = null;
      if (phaseRef.current === 'playing') setFeedback(null);
    }, 1500);
  }

  function handleTimeout() {
    if (phaseRef.current !== 'playing') return;
    const target = targetsRef.current[roundIndexRef.current];
    if (!target) return;
    const prediction = predictionRef.current;
    const recognised = Boolean(prediction && prediction.accepted && prediction.gesture_id !== 'unknown');
    const reason: ResultReason = recognised ? 'timeout' : 'unknown';
    const result: RoundResult = {
      gestureId: target.gesture_id,
      correct: false,
      wrongAttempts: wrongAttemptsRef.current,
      timeLeftMs: 0,
      points: 0,
      reason,
    };
    resultsRef.current = [...resultsRef.current, result];
    setResults([...resultsRef.current]);
    if (wrongFeedbackIdRef.current !== null) {
      window.clearTimeout(wrongFeedbackIdRef.current);
      wrongFeedbackIdRef.current = null;
    }
    setPhaseBoth('feedback');
    setFeedback(
      reason === 'unknown'
        ? {
            kind: 'unknown',
            title: 'No signature recognised',
            detail: 'The model did not see a clear pose before the clock ran out.',
          }
        : {
            kind: 'timeout',
            title: "Time's up",
            detail: `The ${target.display_name} pose did not lock in 45 seconds.`,
          },
    );
    scheduleNext(1900);
  }

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (submitState === 'sending' || submitState === 'done') return;
    const name = playerName.trim().slice(0, 24);
    if (!name) {
      setSubmitState('error');
      setSubmitError('Enter a name for the marquee.');
      return;
    }
    const roundsPlayed = resultsRef.current.length;
    if (roundsPlayed < 1) {
      setSubmitState('error');
      setSubmitError('Finish at least one round before submitting.');
      return;
    }
    const accuracy = (statsRef.current.correct / roundsPlayed) * 100;
    setSubmitState('sending');
    setSubmitError(null);
    try {
      const response = await api.submitScore({
        player_name: name,
        score: statsRef.current.score,
        accuracy: Math.round(accuracy * 100) / 100,
        rounds: roundsPlayed,
        correct: statsRef.current.correct,
      });
      setRank(response.rank ?? response.entry.rank ?? null);
      setSubmitState('done');
      try {
        window.localStorage.setItem(NAME_KEY, name);
      } catch {
        /* storage unavailable */
      }
    } catch (error) {
      setSubmitState('error');
      setSubmitError(error instanceof Error ? error.message : 'Could not save the score.');
    }
  }

  // ------------------------------------------------------------ effects
  // Wait for the camera to actually run before the countdown starts.
  // While it opens, the stage stays on screen (see showStage) so the engine has a video element to use.
  useEffect(() => {
    if (!pendingStart) return;
    if (engine.cameraState === 'running') {
      setPendingStart(false);
      startCountdown();
      return;
    }
    if (engine.cameraState === 'error' || engine.error) {
      setPendingStart(false);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [pendingStart, engine.cameraState, engine.error]);

  // Round clock.
  useEffect(() => {
    if (phase !== 'playing') return;
    const id = window.setInterval(() => {
      if (phaseRef.current !== 'playing') return;
      const remaining = deadlineRef.current - performance.now();
      if (remaining <= 0) {
        setTimeLeftMs(0);
        handleTimeout();
      } else {
        setTimeLeftMs(remaining);
      }
    }, 100);
    return () => window.clearInterval(id);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [phase]);

  // Clear timers and audio when leaving the page.
  useEffect(() => {
    return () => {
      timeoutIdsRef.current.forEach((id) => window.clearTimeout(id));
      timeoutIdsRef.current = [];
      if (wrongFeedbackIdRef.current !== null) window.clearTimeout(wrongFeedbackIdRef.current);
      const audio = audioRef.current;
      if (audio) {
        audio.pause();
        audio.currentTime = 0;
      }
    };
  }, []);

  // ------------------------------------------------------------ derived
  const phaseActive = phase === 'countdown' || phase === 'playing' || phase === 'feedback';
  // The camera stage must be mounted before the engine opens the camera, so it also shows while the intro opens it.
  const showStage = phaseActive || (phase === 'intro' && pendingStart);
  // Keep the first target hidden while the camera is still opening.
  const target = phase === 'intro' ? null : (targets[roundIndex] ?? null);
  const seconds = Math.max(0, Math.ceil(timeLeftMs / 1000));
  const timePct = Math.max(0, Math.min(100, (timeLeftMs / ROUND_MS) * 100));
  const played = results.length;
  const accuracy = played > 0 ? (stats.correct / played) * 100 : 0;
  const lowTime = phase === 'playing' && seconds <= 10;
  const modelsReady = engine.modelsState === 'ready';
  const startLabel = pendingStart ? 'Opening the curtain…' : 'Start the challenge';

  return (
    <PageTransition>
      <PageHeader
        scene="Scene 04"
        eyebrow="Challenge mode"
        title={
          <>
            Five rounds.
            <br />
            <span className="gold-text shimmer-text">Forty-five seconds each.</span>
          </>
        }
        lead="A random signature appears on the card. Hold that exact pose until the model locks it, bank the speed bonus, and sign your name to the marquee."
      />

      <section className="mx-auto max-w-7xl px-6 pb-24 lg:px-10">
        {configError ? (
          <Notice
            tone="error"
            title="The API is offline"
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
            {configError} The challenge needs the local FastAPI backend for the signature list, predictions and
            scores.
          </Notice>
        ) : null}

        {/* ------------------------------------------------------- Intro */}
        {phase === 'intro' && !pendingStart ? (
          <div className="grid gap-10 lg:grid-cols-[1.15fr_0.85fr]">
            <div>
              <p className="eyebrow">The rules</p>
              <h2 className="mt-3 font-display text-3xl font-bold leading-tight text-cream sm:text-4xl">
                One pose. One clock. Five rounds.
              </h2>
              <p className="mt-4 max-w-xl text-[15px] leading-relaxed text-cream/70">
                Every round deals a new star from the trained signatures. Lock the pose before the timer runs
                out. A wrong pose costs time, not the round, so shake it off and go again.
              </p>

              <div className="mt-8 grid grid-cols-3 gap-4 border-y border-gold/15 py-6">
                <Stat value="5" label="Rounds" />
                <Stat value="45s" label="Per round" />
                <Stat value="150" label="Max points / round" />
              </div>

              <div className="mt-8 flex flex-wrap items-center gap-4">
                <button
                  type="button"
                  className="btn-gold"
                  onClick={startGame}
                  disabled={!config || pool.length === 0 || !modelsReady || pendingStart}
                >
                  {pendingStart ? (
                    <>
                      <LoaderCircle size={16} className="animate-spin" aria-hidden="true" /> {startLabel}
                    </>
                  ) : (
                    <>
                      <Play size={16} aria-hidden="true" /> {startLabel}
                    </>
                  )}
                </button>
                <span className="max-w-xs text-xs leading-relaxed text-muted">
                  {engine.modelsState === 'loading'
                    ? 'Loading AI models…'
                    : engine.modelsState === 'error'
                      ? 'AI models failed to load.'
                      : pendingStart
                        ? 'Allow camera access if your browser asks.'
                        : 'The camera opens when you press start. Your video stays on this device.'}
                </span>
              </div>

              {engine.modelsState === 'error' ? (
                <button type="button" className="btn-ghost mt-4" onClick={() => void engine.retryModels()}>
                  <RefreshCw size={14} aria-hidden="true" /> Retry models
                </button>
              ) : null}

              {engine.cameraState === 'error' && engine.error ? (
                <Notice tone="error" title="The camera did not open" className="mt-5">
                  {engine.error}
                </Notice>
              ) : null}

              {config && pool.length === 0 ? (
                <Notice
                  tone="error"
                  title="No trained signatures"
                  className="mt-5"
                  action={
                    <Link to="/dataset" className="btn-ghost !px-3.5 !py-2 text-[11px]">
                      Open dataset
                    </Link>
                  }
                >
                  The current model has no trained gestures to challenge. Collect samples and train the model
                  first.
                </Notice>
              ) : null}
            </div>

            <aside className="border-t border-gold/20 pt-6 lg:border-l lg:border-t-0 lg:pl-10 lg:pt-0">
              <p className="eyebrow text-[10px] text-muted">House rules</p>
              <ol className="mt-5 space-y-5">
                {RULES.map((rule, index) => (
                  <li key={rule.title} className="flex gap-4">
                    <span className="font-poster text-2xl leading-none text-gold/70">{pad2(index + 1)}</span>
                    <div>
                      <p className="font-display text-base font-bold text-cream">{rule.title}</p>
                      <p className="mt-1 text-sm leading-relaxed text-cream/70">{rule.text}</p>
                    </div>
                  </li>
                ))}
              </ol>

              <div className="mt-8 rounded-[4px] border border-gold/20 bg-coal/70 p-5">
                <p className="eyebrow text-[10px]">Scoring</p>
                <dl className="mt-3 space-y-2.5 text-sm">
                  <div className="flex justify-between gap-4">
                    <dt className="text-cream/80">Correct signature</dt>
                    <dd className="text-right text-goldlight">100 pts + up to 50 speed bonus</dd>
                  </div>
                  <div className="flex justify-between gap-4">
                    <dt className="text-cream/80">Wrong signature</dt>
                    <dd className="text-right text-cream/70">No points · −3 seconds</dd>
                  </div>
                  <div className="flex justify-between gap-4">
                    <dt className="text-cream/80">Clock runs out</dt>
                    <dd className="text-right text-cream/70">Round missed · next round starts</dd>
                  </div>
                </dl>
                <p className="mt-3 text-[11px] leading-relaxed text-muted">
                  Accuracy = correct rounds ÷ rounds played. Ending a run early keeps the rounds you already
                  finished.
                </p>
              </div>
            </aside>
          </div>
        ) : null}

        {/* ------------------------------------------- Countdown / play */}
        {showStage ? (
          <div className="grid gap-6 lg:grid-cols-[1.5fr_1fr] lg:items-start">
            <div className="order-2 lg:order-1">
              <CameraStage
                engine={engine}
                idleTitle="Waiting for the camera"
                idleHint="Allow camera access to start the challenge."
              >
                <AnimatePresence>
                  {phase === 'countdown' && countdown > 0 ? (
                    <motion.div
                      key={countdown}
                      initial={{ opacity: 0, scale: 1.2 }}
                      animate={{ opacity: 1, scale: 1 }}
                      exit={{ opacity: 0, scale: 0.85 }}
                      transition={{ duration: 0.22, ease: 'easeOut' }}
                      className="pointer-events-none absolute inset-0 grid place-items-center bg-void/50"
                    >
                      <div className="text-center">
                        <p className="poster-title text-[8rem] leading-none text-goldlight drop-shadow-[0_0_44px_rgba(224,170,69,0.55)] sm:text-[10rem]">
                          {countdown}
                        </p>
                        <p className="eyebrow mt-1">Get into position</p>
                      </div>
                    </motion.div>
                  ) : null}
                </AnimatePresence>

                {target && phase !== 'countdown' ? (
                  <div className="pointer-events-none absolute left-1/2 top-14 -translate-x-1/2 rounded-[2px] border border-gold/40 bg-void/80 px-3 py-1.5 text-center backdrop-blur sm:top-5">
                    <p className="text-[9px] font-bold uppercase tracking-[0.24em] text-gold">Target</p>
                    <p className="font-display text-sm font-semibold text-cream">{target.display_name}</p>
                  </div>
                ) : null}
              </CameraStage>

              {engine.cameraState === 'error' || engine.error ? (
                <Notice
                  tone="error"
                  title="The camera hit a problem"
                  className="mt-4"
                  action={
                    <button
                      type="button"
                      className="btn-ghost !px-3.5 !py-2 text-[11px]"
                      onClick={startGame}
                      disabled={pendingStart}
                    >
                      <RefreshCw size={13} aria-hidden="true" /> Restart run
                    </button>
                  }
                >
                  {engine.error ?? 'Check the camera permission in your browser, then restart the run.'}
                </Notice>
              ) : null}
            </div>

            <aside className="order-1 flex flex-col gap-4 lg:order-2">
              {/* Round + clock */}
              <div className="rounded-[4px] border border-gold/20 bg-coal/80 p-5 sm:p-6">
                <div className="flex items-start justify-between gap-4">
                  <div>
                    <p className="eyebrow text-[10px] text-muted">Round</p>
                    <p className="poster-title mt-1 text-4xl leading-none text-cream">
                      {roundIndex + 1}
                      <span className="text-xl text-muted"> / {TOTAL_ROUNDS}</span>
                    </p>
                  </div>
                  <div className="text-right">
                    <p className="eyebrow text-[10px] text-muted">Clock</p>
                    <p
                      className={`poster-title mt-1 text-5xl leading-none tabular-nums ${
                        lowTime ? 'text-red-300' : 'text-goldlight'
                      }`}
                    >
                      {pad2(seconds)}
                      <span className="ml-1 text-base text-muted">s</span>
                    </p>
                  </div>
                </div>
                <div
                  className="mt-4 h-1.5 overflow-hidden rounded-full bg-white/[0.06]"
                  role="progressbar"
                  aria-valuemin={0}
                  aria-valuemax={45}
                  aria-valuenow={seconds}
                  aria-label="Round timer"
                >
                  <div
                    className={`h-full rounded-full transition-[width] duration-100 ${
                      lowTime ? 'bg-blood' : 'bg-gradient-to-r from-bronze to-gold'
                    }`}
                    style={{ width: `${timePct}%` }}
                  />
                </div>
                {phase === 'countdown' ? (
                  <p className="mt-3 text-center text-sm text-goldlight">
                    First pose in {countdown}… relax, then copy the target card.
                  </p>
                ) : null}
                {phase === 'feedback' ? (
                  <p className="mt-3 text-center text-sm text-cream/70">
                    {results.length >= TOTAL_ROUNDS ? 'That was the final round.' : 'Next target loading…'}
                  </p>
                ) : null}
              </div>

              {/* Target card */}
              {target ? (
                <div className="overflow-hidden rounded-[4px] border border-gold/20 bg-coal">
                  <div className="relative aspect-[16/9] overflow-hidden bg-[#0b0908]">
                    <img
                      src={assetUrl(target.reference_image)}
                      alt={`${target.display_name} target pose`}
                      className="h-full w-full object-contain"
                    />
                    <div
                      className="absolute inset-0 bg-gradient-to-t from-void via-void/30 to-transparent"
                      aria-hidden="true"
                    />
                    <div className="absolute inset-x-4 bottom-3">
                      <p className="eyebrow flex items-center gap-1.5 text-[10px]">
                        <Target size={11} aria-hidden="true" /> Your target
                      </p>
                      <p className="poster-title text-shadow-cinema mt-0.5 text-3xl text-cream sm:text-4xl">
                        {target.actor_name}
                      </p>
                      <p className="text-[10px] font-semibold uppercase tracking-[0.2em] text-gold">
                        {target.display_name} · {target.movie_name}
                      </p>
                    </div>
                  </div>
                  <ul className="space-y-2 p-4 text-[13px] leading-relaxed text-cream/80">
                    {target.instructions.slice(0, 3).map((step, index) => (
                      <li key={index} className="flex gap-2.5">
                        <span className="font-poster text-base leading-none text-gold">{pad2(index + 1)}</span>
                        <span>{step}</span>
                      </li>
                    ))}
                  </ul>
                </div>
              ) : null}

              {/* Feedback */}
              <AnimatePresence mode="wait">
                {feedback ? (
                  <motion.div
                    key={`${feedback.kind}-${feedback.title}-${feedback.detail}`}
                    initial={{ opacity: 0, y: 8 }}
                    animate={{ opacity: 1, y: 0 }}
                    exit={{ opacity: 0, y: -6 }}
                    transition={{ duration: 0.2, ease: 'easeOut' }}
                    className={`rounded-[4px] border p-4 ${
                      feedback.kind === 'correct'
                        ? 'border-gold/60 bg-gold/10'
                        : 'border-blood/50 bg-crimson/20'
                    }`}
                    role="status"
                  >
                    <p className="flex items-center gap-2 font-display text-base font-bold text-cream">
                      {feedback.kind === 'correct' ? (
                        <CircleCheck size={18} className="shrink-0 text-gold" aria-hidden="true" />
                      ) : (
                        <X size={18} className="shrink-0 text-red-300" aria-hidden="true" />
                      )}
                      {feedback.title}
                    </p>
                    <p className="mt-1 text-[13px] leading-relaxed text-cream/80">{feedback.detail}</p>
                  </motion.div>
                ) : null}
              </AnimatePresence>

              {/* Live stats */}
              <div className="grid grid-cols-3 gap-3">
                <MiniStat label="Score" value={String(stats.score)} />
                <MiniStat label="Won" value={String(stats.correct)} />
                <MiniStat label="Attempts" value={String(stats.attempts)} />
              </div>

              <button type="button" onClick={endRun} className="btn-ghost w-full">
                <Square size={13} aria-hidden="true" /> {played > 0 ? 'End run & see score' : 'Cancel run'}
              </button>
            </aside>
          </div>
        ) : null}

        {/* ---------------------------------------------------- Finished */}
        {phase === 'finished' ? (
          <div className="grid gap-8 lg:grid-cols-[0.92fr_1.08fr]">
            <div className="glass-strong relative overflow-hidden rounded-[4px] p-6 sm:p-8">
              <p className="eyebrow">Final cut</p>
              <p className="poster-title gold-text shimmer-text mt-2 text-8xl leading-none">{stats.score}</p>
              <p className="mt-1 text-[10px] font-bold uppercase tracking-[0.24em] text-muted">points</p>

              <div className="mt-6 grid grid-cols-3 gap-4 border-t border-gold/15 pt-5">
                <Stat value={`${accuracy.toFixed(0)}%`} label="Accuracy" />
                <Stat value={`${stats.correct}/${played}`} label="Rounds won" />
                <Stat value={String(stats.attempts)} label="Attempts" />
              </div>
              {played < TOTAL_ROUNDS ? (
                <p className="mt-4 text-xs leading-relaxed text-muted">
                  Run ended early after {played} of {TOTAL_ROUNDS} rounds. Accuracy uses the rounds you played.
                </p>
              ) : null}

              <div className="mt-7">
                {submitState === 'done' ? (
                  <div className="rounded-[4px] border border-gold/40 bg-gold/10 p-4">
                    <p className="flex items-center gap-2 font-display text-base font-bold text-cream">
                      <Crown size={16} className="shrink-0 text-gold" aria-hidden="true" /> You are on the
                      marquee{rank ? ` at #${rank}` : ''}.
                    </p>
                    <p className="mt-1 text-xs leading-relaxed text-cream/70">
                      Score {stats.score} · {accuracy.toFixed(0)}% accuracy. Saved to the local leaderboard.
                    </p>
                    <Link to="/leaderboard" className="btn-gold mt-4 !px-4 !py-2.5 text-[11px]">
                      <Trophy size={14} aria-hidden="true" /> View leaderboard
                    </Link>
                  </div>
                ) : (
                  <form onSubmit={handleSubmit} className="space-y-3" noValidate>
                    <label className="field-label" htmlFor="player-name">
                      Name on the marquee
                    </label>
                    <div className="flex flex-col gap-3 sm:flex-row">
                      <input
                        id="player-name"
                        className="field"
                        value={playerName}
                        onChange={(event) => setPlayerName(event.target.value)}
                        maxLength={24}
                        placeholder="Your name"
                        autoComplete="nickname"
                      />
                      <button type="submit" className="btn-gold shrink-0" disabled={submitState === 'sending'}>
                        {submitState === 'sending' ? (
                          <>
                            <LoaderCircle size={15} className="animate-spin" aria-hidden="true" /> Saving…
                          </>
                        ) : (
                          <>
                            <Trophy size={15} aria-hidden="true" /> Submit score
                          </>
                        )}
                      </button>
                    </div>
                    {submitError ? (
                      <p className="text-xs text-red-300" role="alert">
                        {submitError}
                      </p>
                    ) : null}
                    <p className="text-[11px] leading-relaxed text-muted">
                      Scores are stored by the local API in backend/data/leaderboard.json. Nothing leaves this
                      machine.
                    </p>
                  </form>
                )}
              </div>

              <div className="mt-6 flex flex-wrap gap-3">
                <button type="button" className="btn-ghost" onClick={startGame} disabled={pendingStart}>
                  {pendingStart ? (
                    <LoaderCircle size={14} className="animate-spin" aria-hidden="true" />
                  ) : (
                    <RotateCcw size={14} aria-hidden="true" />
                  )}{' '}
                  Play again
                </button>
                <button type="button" className="btn-ghost" onClick={resetGame}>
                  Back to lobby
                </button>
              </div>
            </div>

            <div>
              <p className="eyebrow text-[10px] text-muted">Round by round</p>
              <ol className="mt-4">
                {targets.map((gesture, index) => {
                  const result = results[index];
                  return (
                    <li
                      key={`${gesture.gesture_id}-${index}`}
                      className={`flex items-center gap-4 border-b border-gold/10 py-3 ${result ? '' : 'opacity-45'}`}
                    >
                      <span className="w-8 shrink-0 font-poster text-2xl leading-none text-gold/80">
                        {pad2(index + 1)}
                      </span>
                      <span className="min-w-0 flex-1">
                        <span className="block truncate font-display text-sm font-semibold text-cream">
                          {gesture.display_name}
                        </span>
                        <span className="text-[11px] text-muted">
                          {gesture.actor_name}
                          {result && result.wrongAttempts > 0
                            ? ` · ${result.wrongAttempts} wrong attempt${result.wrongAttempts === 1 ? '' : 's'}`
                            : ''}
                        </span>
                      </span>
                      <span className="shrink-0 text-right">
                        {result ? (
                          result.correct ? (
                            <span className="font-poster text-2xl leading-none text-goldlight">
                              +{result.points}
                            </span>
                          ) : (
                            <span className="text-[10px] font-bold uppercase tracking-[0.14em] text-red-300">
                              {result.reason === 'unknown' ? 'Not recognised' : "Time's up"}
                            </span>
                          )
                        ) : (
                          <span className="text-[10px] uppercase tracking-[0.14em] text-muted">Not played</span>
                        )}
                      </span>
                    </li>
                  );
                })}
              </ol>
              <div className="mt-6 flex flex-wrap gap-3">
                <Link to="/gallery" className="btn-ghost">
                  Study the poses
                </Link>
                <Link to="/leaderboard" className="btn-ghost">
                  <Trophy size={14} aria-hidden="true" /> Leaderboard
                </Link>
              </div>
            </div>
          </div>
        ) : null}
      </section>
    </PageTransition>
  );
}
