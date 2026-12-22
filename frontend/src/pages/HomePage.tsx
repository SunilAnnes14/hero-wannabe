import { useCallback, useEffect, useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import { AnimatePresence, motion, useReducedMotion } from 'framer-motion';
import { Camera, LoaderCircle, Square } from 'lucide-react';

import Brand from '../components/Brand';
import CameraStage from '../components/CameraStage';
import CinemaOverlay from '../components/CinemaOverlay';
import { useConfig } from '../hooks/useConfig';
import { useGestureEngine, type StableEvent } from '../hooks/useGestureEngine';
import { percent } from '../lib/format';
import type { GestureConfig } from '../types';

/* ---------------- ink canvas: pointer-following metaball ink ---------------- */

function InkCanvas({ className }: { className?: string }) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const pointerRef = useRef({ x: 0.5, y: 0.5, active: false });
  const reduced = useReducedMotion();

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    let raf = 0;
    const blobs: { x: number; y: number; vx: number; vy: number; r: number }[] = [];
    for (let i = 0; i < 6; i++) {
      blobs.push({ x: Math.random(), y: Math.random(), vx: 0, vy: 0, r: 0.08 + Math.random() * 0.12 });
    }

    const resize = () => {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = canvas.clientWidth * dpr;
      canvas.height = canvas.clientHeight * dpr;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    };
    resize();
    window.addEventListener('resize', resize);

    const onMove = (e: PointerEvent) => {
      const rect = canvas.getBoundingClientRect();
      pointerRef.current.x = (e.clientX - rect.left) / rect.width;
      pointerRef.current.y = (e.clientY - rect.top) / rect.height;
      pointerRef.current.active = true;
    };
    const onLeave = () => (pointerRef.current.active = false);
    window.addEventListener('pointermove', onMove);
    window.addEventListener('pointerleave', onLeave);

    const draw = () => {
      const w = canvas.clientWidth;
      const h = canvas.clientHeight;
      ctx.clearRect(0, 0, w, h);
      const px = pointerRef.current.x * w;
      const py = pointerRef.current.y * h;

      // drift blobs toward pointer
      for (const b of blobs) {
        const tx = pointerRef.current.active ? px : w / 2;
        const ty = pointerRef.current.active ? py : h / 2;
        b.vx += (tx - b.x * w) * 0.0008;
        b.vy += (ty - b.y * h) * 0.0008;
        b.vx *= 0.92;
        b.vy *= 0.92;
        b.x += b.vx / w;
        b.y += b.vy / h;
        if (b.x < 0) b.x = 0;
        if (b.x > 1) b.x = 1;
        if (b.y < 0) b.y = 0;
        if (b.y > 1) b.y = 1;
      }

      // draw metaball-ish blobs
      ctx.globalCompositeOperation = 'lighter';
      for (const b of blobs) {
        const gx = b.x * w;
        const gy = b.y * h;
        const gr = Math.max(40, b.r * Math.min(w, h) * 1.6);
        const grad = ctx.createRadialGradient(gx, gy, 0, gx, gy, gr);
        grad.addColorStop(0, 'rgba(246,212,0,0.55)');
        grad.addColorStop(0.5, 'rgba(246,212,0,0.18)');
        grad.addColorStop(1, 'rgba(246,212,0,0)');
        ctx.fillStyle = grad;
        ctx.beginPath();
        ctx.arc(gx, gy, gr, 0, Math.PI * 2);
        ctx.fill();
      }
      // pointer blob
      if (pointerRef.current.active) {
        const gr = 120;
        const grad = ctx.createRadialGradient(px, py, 0, px, py, gr);
        grad.addColorStop(0, 'rgba(255,255,255,0.35)');
        grad.addColorStop(0.4, 'rgba(246,212,0,0.25)');
        grad.addColorStop(1, 'rgba(246,212,0,0)');
        ctx.fillStyle = grad;
        ctx.beginPath();
        ctx.arc(px, py, gr, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.globalCompositeOperation = 'source-over';

      if (!reduced) raf = requestAnimationFrame(draw);
    };
    draw();
    if (!reduced) raf = requestAnimationFrame(draw);

    return () => {
      cancelAnimationFrame(raf);
      window.removeEventListener('resize', resize);
      window.removeEventListener('pointermove', onMove);
      window.removeEventListener('pointerleave', onLeave);
    };
  }, [reduced]);

  return <canvas ref={canvasRef} className={className} aria-hidden="true" />;
}

/* ---------------- loader ---------------- */

function Loader({ onDone }: { onDone: () => void }) {
  const reduced = useReducedMotion();
  const doneRef = useRef(false);
  const finish = useCallback(() => {
    if (doneRef.current) return;
    doneRef.current = true;
    onDone();
  }, [onDone]);
  useEffect(() => {
    const t = window.setTimeout(finish, reduced ? 400 : 1700);
    return () => window.clearTimeout(t);
  }, [finish, reduced]);
  return (
    <motion.div
      className="fixed inset-0 z-[80] grid place-items-center bg-navydeep"
      initial={{ opacity: 1 }}
      animate={{ opacity: 0 }}
      transition={{ duration: 0.6, delay: reduced ? 0.2 : 1.3, ease: 'easeOut' }}
      onAnimationComplete={finish}
      aria-hidden="true"
    >
      <div className="relative h-40 w-40">
        <motion.span
          className="absolute left-1/2 top-1/2 h-3 w-3 -translate-x-1/2 -translate-y-1/2 rounded-full bg-yellow"
          animate={reduced ? {} : { scale: [1, 0.2, 1], rotate: [0, 45, 0] }}
          transition={{ duration: 1.2, ease: 'easeInOut' }}
        />
        <motion.div
          className="absolute inset-0 rounded-full border border-yellow/30"
          animate={reduced ? {} : { scale: [0.6, 1.6], opacity: [0.8, 0] }}
          transition={{ duration: 1.2, ease: 'easeOut', repeat: Infinity }}
        />
      </div>
    </motion.div>
  );
}

/* ---------------- star tile ---------------- */

const STARS = [
  { id: 'rajini_baba', short: 'Rajini', name: 'Rajinikanth', film: 'Baasha', year: 1995, color: '#ff4b3a', gesture: 'rajini_baba' },
  { id: 'ajith_dance_pose', short: 'Ajith', name: 'Ajith Kumar', film: 'Billa 2', year: 2012, color: '#4aa3ff', gesture: 'ajith_dance_pose' },
  { id: 'kamal_eye_circle', short: 'Kamal', name: 'Kamal Haasan', film: 'Vettaiyaadu Vilaiyaadu', year: 2006, color: '#9ff27a', gesture: 'kamal_eye_circle' },
  { id: 'vijay_thuppakki_neck_tilt', short: 'Vijay', name: 'Thalapathy Vijay', film: 'Thuppakki', year: 2012, color: '#c9a7ff', gesture: 'vijay_thuppakki_neck_tilt' },
];

function StarCard({
  star,
  index,
  onPreview,
}: {
  star: (typeof STARS)[number];
  index: number;
  onPreview: (id: string) => void;
}) {
  const ref = useRef<HTMLButtonElement | null>(null);
  const [pos, setPos] = useState({ x: 50, y: 50, active: false });

  return (
    <button
      ref={ref}
      type="button"
      onClick={() => {
        onPreview(star.id);
      }}
      onMouseMove={(e) => {
        const r = ref.current?.getBoundingClientRect();
        if (!r) return;
        setPos({ x: ((e.clientX - r.left) / r.width) * 100, y: ((e.clientY - r.top) / r.height) * 100, active: true });
      }}
      onMouseLeave={() => setPos((p) => ({ ...p, active: false }))}
      onFocus={() => setPos({ x: 50, y: 50, active: true })}
      onBlur={() => setPos((p) => ({ ...p, active: false }))}
      className="group relative overflow-hidden rounded-2xl border border-white/10 bg-ink p-6 text-left transition hover:border-yellow/40 focus-visible:outline-none"
      aria-label={`Preview ${star.name} cue card`}
    >
      <span
        className="pointer-events-none absolute inset-0 transition-opacity duration-300"
        style={{
          opacity: pos.active ? 1 : 0,
          background: `radial-gradient(180px circle at ${pos.x}% ${pos.y}%, ${star.color}55, transparent 70%)`,
        }}
        aria-hidden="true"
      />
      <span className="relative block">
        <span className="font-display text-xs font-bold uppercase tracking-[0.24em] text-muted">
          {String(index + 1).padStart(2, '0')}
        </span>
        <span
          className="mt-6 block font-display text-3xl font-extrabold leading-none"
          style={{ color: star.color }}
        >
          {star.short}
        </span>
        <span className="mt-2 block font-display text-lg font-semibold text-cream">{star.name}</span>
        <span className="mt-1 block text-sm text-muted">
          {star.film} ({star.year})
        </span>
      </span>
    </button>
  );
}

/* ---------------- main page ---------------- */

export default function HomePage() {
  const [loaded, setLoaded] = useState(false);
  const { config } = useConfig();
  const [cueGesture, setCueGesture] = useState<GestureConfig | null>(null);
  const [cueConfidence] = useState(0.92);

  const handleStable = useCallback((event: StableEvent) => {
    setCueGesture(event.gesture);
  }, []);
  const engine = useGestureEngine({ config, onStable: handleStable });

  const gestures = config?.gestures ?? [];
  const resolveGesture = (idOrGesture: unknown): GestureConfig | null => {
    if (idOrGesture && typeof idOrGesture === 'object' && 'gesture_id' in (idOrGesture as object)) {
      return idOrGesture as GestureConfig;
    }
    return gestures.find((g) => g.gesture_id === idOrGesture) ?? null;
  };

  const scrollTo = (id: string) => {
    document.getElementById(id)?.scrollIntoView({ behavior: 'smooth', block: 'start' });
  };

  const reduced = useReducedMotion();

  return (
    <>
      <AnimatePresence>{!loaded ? <Loader onDone={() => setLoaded(true)} /> : null}</AnimatePresence>

      {/* ---------------- Hero ---------------- */}
      <section className="relative min-h-screen overflow-hidden bg-navydeep">
        <InkCanvas className="absolute inset-0 h-full w-full" />
        <div className="absolute inset-0 bg-gradient-to-b from-navydeep/40 via-transparent to-ink" aria-hidden="true" />

        <header className="relative z-10 mx-auto flex max-w-7xl items-center justify-between px-5 py-5 sm:px-6 lg:px-10">
          <Link to="/" aria-label="KOLLYWOOD AI home" className="rounded-sm min-h-[44px] flex items-center">
            <Brand />
          </Link>
          <nav className="hidden items-center gap-2 md:flex" aria-label="Hero nav">
            {['Stage', 'Stars', 'Teach'].map((label) => (
              <button
                key={label}
                type="button"
                onClick={() => scrollTo(label.toLowerCase())}
                className="rounded-full border border-white/15 bg-white/5 px-4 py-2 text-xs font-bold uppercase tracking-[0.18em] text-cream transition hover:border-yellow hover:text-yellow focus-visible:outline-none"
              >
                {label}
              </button>
            ))}
          </nav>
        </header>

        <div className="relative z-10 mx-auto flex max-w-7xl flex-col items-start px-5 pb-24 pt-16 sm:px-6 lg:px-10 lg:pt-24">
          <p className="font-display text-xs font-bold uppercase tracking-[0.3em] text-yellow">Kollywood AI</p>
          <h1 className="mt-4 font-display text-[clamp(3.5rem,12vw,9rem)] font-extrabold leading-[0.9] tracking-tight text-cream">
            Kollywood
            <span className="ml-3 inline-block font-script text-yellow" style={{ fontSize: '0.55em' }}>
              AI
            </span>
          </h1>
          <p className="mt-6 max-w-xl font-display text-xl font-semibold text-cream/80 sm:text-2xl">
            Strike the pose. Cue the dialogue.
          </p>

          {/* clapperboard SVG */}
          <svg
            className="mt-10 h-24 w-24 text-yellow"
            viewBox="0 0 120 120"
            fill="none"
            aria-hidden="true"
          >
            <rect x="18" y="34" width="84" height="62" rx="6" stroke="currentColor" strokeWidth="3" />
            <path d="M18 34 L30 18 H102 L90 34 Z" stroke="currentColor" strokeWidth="3" fill="none" />
            <line x1="34" y1="18" x2="26" y2="34" stroke="currentColor" strokeWidth="3" />
            <line x1="52" y1="18" x2="44" y2="34" stroke="currentColor" strokeWidth="3" />
            <line x1="70" y1="18" x2="62" y2="34" stroke="currentColor" strokeWidth="3" />
            <line x1="88" y1="18" x2="80" y2="34" stroke="currentColor" strokeWidth="3" />
            <circle cx="60" cy="65" r="12" stroke="currentColor" strokeWidth="3" />
            <polygon points="56,59 56,71 68,65" fill="currentColor" />
          </svg>

          <div className="mt-10 flex flex-wrap gap-3">
            <button
              type="button"
              onClick={() => scrollTo('stage')}
              className="rounded-full bg-yellow px-6 py-3 text-sm font-bold uppercase tracking-[0.16em] text-ink transition hover:bg-yellowsoft focus-visible:outline-none"
            >
              Enter stage
            </button>
            <button
              type="button"
              onClick={() => scrollTo('stars')}
              className="rounded-full border border-white/20 bg-white/5 px-6 py-3 text-sm font-bold uppercase tracking-[0.16em] text-cream transition hover:border-yellow hover:text-yellow focus-visible:outline-none"
            >
              Meet the stars
            </button>
          </div>
        </div>
      </section>

      {/* ---------------- Stage ---------------- */}
      <section id="stage" className="relative bg-ink px-5 py-20 sm:px-6 lg:px-10">
        <div className="mx-auto max-w-7xl">
          <div className="mb-8 flex flex-col gap-2">
            <p className="font-display text-xs font-bold uppercase tracking-[0.3em] text-yellow">Stage</p>
            <h2 className="font-display text-[clamp(2rem,5vw,3.5rem)] font-extrabold leading-tight text-cream">
              Take the stage. Hold the signature.
            </h2>
            <p className="max-w-2xl text-cream/70">
              Allow the camera and strike one of the signatures. When the model agrees across five steady frames, the
              star, the film and the dialogue take over the screen. Video never leaves your browser.
            </p>
          </div>

          <div className="grid gap-6 lg:grid-cols-[1.55fr_1fr]">
            <div>
              <CameraStage engine={engine}>
                {null}
              </CameraStage>
              <div className="mt-4 flex flex-wrap items-center gap-3">
                {engine.cameraState === 'running' ? (
                  <button type="button" className="rounded-full border border-white/20 bg-white/5 px-5 py-3 text-xs font-bold uppercase tracking-[0.16em] text-cream transition hover:border-yellow hover:text-yellow focus-visible:outline-none min-h-[44px]" onClick={engine.stopCamera}>
                    <Square size={14} className="mr-2 inline" aria-hidden="true" /> Stop camera
                  </button>
                ) : (
                  <button
                    type="button"
                    className="rounded-full bg-yellow px-5 py-3 text-xs font-bold uppercase tracking-[0.16em] text-ink transition hover:bg-yellowsoft focus-visible:outline-none disabled:opacity-40 min-h-[44px]"
                    onClick={() => void engine.startCamera()}
                    disabled={!config || engine.modelsState !== 'ready' || engine.cameraState === 'starting'}
                  >
                    {engine.cameraState === 'starting' ? (
                      <><LoaderCircle size={14} className="mr-2 inline animate-spin" aria-hidden="true" /> Starting…</>
                    ) : (
                      <><Camera size={14} className="mr-2 inline" aria-hidden="true" /> Start Camera</>
                    )}
                  </button>
                )}
                <span className="text-xs text-muted">
                  {engine.cameraState === 'running'
                    ? engine.state.candidateId
                      ? `${Math.min(engine.state.candidateCount, engine.state.candidateRequired)}/${engine.state.candidateRequired} frames`
                      : 'Reading…'
                    : 'Camera off'}
                </span>
              </div>
              {/* 5-dot agreement meter */}
              <div className="mt-3 flex items-center gap-2">
                {Array.from({ length: 5 }).map((_, i) => {
                  const filled =
                    engine.cameraState === 'running' &&
                    engine.state.candidateId &&
                    engine.state.candidateId !== 'unknown' &&
                    i < engine.state.candidateCount;
                  return (
                    <span
                      key={i}
                      className={`h-3 w-3 rounded-full transition ${filled ? 'bg-yellow' : 'bg-white/15'}`}
                      aria-hidden="true"
                    />
                  );
                })}
                <span className="ml-2 text-xs text-muted">
                  {engine.cameraState === 'running' && engine.state.stableId && engine.state.stableId !== 'unknown'
                    ? 'Locked'
                    : 'Hold the pose'}
                </span>
              </div>
              <p className="mt-3 text-xs text-muted">Video never leaves your browser.</p>
            </div>

            <div className="flex flex-col gap-4">
              <div className="rounded-2xl border border-white/10 bg-navydeep p-5">
                <p className="font-display text-xs font-bold uppercase tracking-[0.24em] text-muted">The reading</p>
                <div className="mt-3 min-h-[96px]">
                  {engine.cameraState !== 'running' ? (
                    <p className="text-cream/70">Start the camera to begin.</p>
                  ) : engine.state.stableId && engine.state.stableId !== 'unknown' ? (
                    <p className="font-display text-2xl font-bold text-yellow">Locked in</p>
                  ) : engine.state.candidateId ? (
                    <p className="font-display text-2xl font-bold text-cream">Confirming…</p>
                  ) : (
                    <p className="font-display text-2xl font-bold text-cream/80">Searching…</p>
                  )}
                </div>
                <p className="mt-2 text-sm text-muted">
                  {engine.state.prediction ? `Confidence ${percent(engine.state.prediction.confidence)}` : '—'}
                </p>
              </div>

              <div className="rounded-2xl border border-white/10 bg-navydeep p-5">
                <p className="font-display text-xs font-bold uppercase tracking-[0.24em] text-muted">Aim for</p>
                <div className="mt-3 flex flex-wrap gap-2">
                  {(config?.gestures ?? []).map((g) => (
                    <span
                      key={g.gesture_id}
                      className="rounded-full border border-white/15 bg-white/5 px-3 py-1.5 text-xs font-semibold text-cream/80"
                    >
                      {g.display_name}
                    </span>
                  ))}
                </div>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* ---------------- How it works ---------------- */}
      <section className="relative overflow-hidden bg-yellow px-5 py-24 text-ink sm:px-6 lg:px-10">
        <div className="absolute -top-12 left-0 right-0 h-12" aria-hidden="true">
          <svg viewBox="0 0 1440 48" preserveAspectRatio="none" className="h-full w-full">
            <path d="M0,48 C360,0 1080,0 1440,48 L1440,48 L0,48 Z" fill="#f6d400" />
          </svg>
        </div>
        <div className="mx-auto max-w-7xl">
          <p className="font-display text-xs font-bold uppercase tracking-[0.3em] text-ink/70">How it works</p>
          <div className="mt-6 space-y-4">
            {[
              'Camera tracks your face, shoulders and hands on device.',
              'A local model reads the gesture from landmarks.',
              'Five steady frames lock the signature.',
              'The star, film and dialogue take over the screen.',
            ].map((line, i) => (
              <motion.p
                key={line}
                initial={reduced ? false : { opacity: 0, y: 24 }}
                whileInView={reduced ? {} : { opacity: 1, y: 0 }}
                viewport={{ once: true, amount: 0.4 }}
                transition={{ duration: 0.5, delay: i * 0.08 }}
                className="font-display text-[clamp(1.5rem,4vw,2.75rem)] font-extrabold leading-tight tracking-tight"
              >
                {line}
              </motion.p>
            ))}
          </div>
        </div>
      </section>

      {/* ---------------- Stars ---------------- */}
      <section id="stars" className="bg-ink px-5 py-20 sm:px-6 lg:px-10">
        <div className="mx-auto max-w-7xl">
          <p className="font-display text-xs font-bold uppercase tracking-[0.3em] text-yellow">Stars</p>
          <h2 className="mt-3 font-display text-[clamp(2rem,5vw,3.5rem)] font-extrabold leading-tight text-cream">
            Four signatures. Four stars.
          </h2>
          <div className="mt-8 grid grid-cols-2 gap-4 lg:grid-cols-4">
            {STARS.map((star, i) => (
              <StarCard
                key={star.id}
                star={star}
                index={i}
                onPreview={(id) => {
                  const resolved = resolveGesture(id);
                  if (resolved) setCueGesture(resolved);
                }}
              />
            ))}
          </div>
          <p className="mt-4 text-xs text-muted">Click a card to preview its cue card. No photos or posters used.</p>
        </div>
      </section>

      {/* ---------------- Teach ---------------- */}
      <section id="teach" className="bg-navydeep px-5 py-20 sm:px-6 lg:px-10">
        <div className="mx-auto max-w-7xl">
          <p className="font-display text-xs font-bold uppercase tracking-[0.3em] text-yellow">Teach</p>
          <h2 className="mt-3 font-display text-[clamp(2rem,5vw,3.5rem)] font-extrabold leading-tight text-cream">
            Make it yours.
          </h2>
          <div className="mt-8 grid gap-4 md:grid-cols-3">
            {[
              { title: 'Collect samples', desc: 'Capture real landmark samples from your webcam.', href: '/live' },
              { title: 'New gesture', desc: 'Define a custom gesture with steps and dialogue.', href: '/dataset' },
              { title: 'Retrain', desc: 'Retrain the local model with your samples.', href: '/dataset' },
            ].map((card) => (
              <Link
                key={card.title}
                to={card.href}
                className="group block rounded-2xl border border-white/10 bg-ink p-6 transition hover:border-yellow/40 focus-visible:outline-none"
              >
                <h3 className="font-display text-xl font-bold text-cream">{card.title}</h3>
                <p className="mt-2 text-sm text-muted">{card.desc}</p>
                <span className="mt-4 inline-block text-xs font-bold uppercase tracking-[0.18em] text-yellow group-hover:underline">
                  Open →
                </span>
              </Link>
            ))}
          </div>
        </div>
      </section>

      {/* ---------------- Cue card ---------------- */}
      <AnimatePresence>
        {cueGesture ? (
          <CinemaOverlay
            key={cueGesture.gesture_id + cueConfidence}
            gesture={cueGesture}
            confidence={cueConfidence}
            onClose={() => setCueGesture(null)}
          />
        ) : null}
      </AnimatePresence>
    </>
  );
}
