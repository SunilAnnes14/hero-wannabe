import { useCallback, useEffect, useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import { motion } from 'framer-motion';
import { Camera, Quote, RotateCcw, Volume2, VolumeX, X } from 'lucide-react';

import { assetUrl } from '../lib/api';
import { percent } from '../lib/format';
import type { GestureConfig } from '../types';

type AudioState = 'none' | 'loading' | 'playing' | 'ended' | 'blocked' | 'error';

interface CinemaOverlayProps {
  gesture: GestureConfig;
  confidence: number;
  onClose: () => void;
}

function Equalizer({ active }: { active: boolean }) {
  const bars = [0.45, 0.9, 0.65, 1, 0.55, 0.8];
  return (
    <span className="flex h-5 items-end gap-[3px]" aria-hidden="true">
      {bars.map((height, index) => (
        <span
          key={index}
          className={`w-[3px] rounded-sm bg-gold ${active ? 'eq-bar' : ''}`}
          style={{ height: `${height * 100}%`, animationDelay: `${index * 0.11}s` }}
        />
      ))}
    </span>
  );
}

function isAutoplayBlock(error: unknown): boolean {
  return error instanceof DOMException && error.name === 'NotAllowedError';
}

/** Full-stage dialogue cue shown when a signature locks. */
export default function CinemaOverlay({ gesture, confidence, onClose }: CinemaOverlayProps) {
  const url = gesture.dialogue_audio ? assetUrl(gesture.dialogue_audio) : '';
  const [audioState, setAudioState] = useState<AudioState>(url ? 'loading' : 'none');
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const closeRef = useRef<HTMLButtonElement | null>(null);

  // Start (or restart) the dialogue clip whenever the gesture changes.
  useEffect(() => {
    if (!url) {
      setAudioState('none');
      return;
    }
    const audio = new Audio(url);
    audio.preload = 'auto';
    audioRef.current = audio;
    setAudioState('playing');
    audio.play().catch((error: unknown) => {
      setAudioState(isAutoplayBlock(error) ? 'blocked' : 'error');
    });
    const onEnded = () => setAudioState('ended');
    const onError = () => setAudioState('error');
    audio.addEventListener('ended', onEnded);
    audio.addEventListener('error', onError);
    return () => {
      audio.pause();
      audio.removeEventListener('ended', onEnded);
      audio.removeEventListener('error', onError);
      if (audioRef.current === audio) audioRef.current = null;
    };
  }, [url]);

  // Escape closes; background scroll is locked while the cue is up.
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKey);
    const previousOverflow = document.body.style.overflow;
    document.body.style.overflow = 'hidden';
    closeRef.current?.focus();
    return () => {
      window.removeEventListener('keydown', onKey);
      document.body.style.overflow = previousOverflow;
    };
  }, [onClose]);

  const replay = useCallback(() => {
    const audio = audioRef.current;
    if (!audio) return;
    audio.currentTime = 0;
    setAudioState('playing');
    audio.play().catch((error: unknown) => {
      setAudioState(isAutoplayBlock(error) ? 'blocked' : 'error');
    });
  }, []);

  const year = gesture.movie_year ? ` (${gesture.movie_year})` : '';
  const headline = gesture.detected_headline ?? `${gesture.actor_name.toUpperCase()} DETECTED`;

  return (
    <motion.div
      className="fixed inset-0 z-[70] flex items-center justify-center overflow-y-auto bg-void/90 px-4 py-8 backdrop-blur-md"
      initial={{ opacity: 0 }}
      animate={{ opacity: 1 }}
      exit={{ opacity: 0 }}
      transition={{ duration: 0.25, ease: 'easeOut' }}
      role="dialog"
      aria-modal="true"
      aria-label={`${gesture.actor_name} detected — ${gesture.display_name}`}
    >
      <div
        className="pointer-events-none absolute inset-0 bg-[radial-gradient(60%_55%_at_50%_35%,rgba(143,17,24,0.52),transparent_70%)]"
        aria-hidden="true"
      />

      <motion.div
        className="relative my-auto w-full max-w-5xl"
        initial={{ opacity: 0, scale: 0.96, y: 18 }}
        animate={{ opacity: 1, scale: 1, y: 0 }}
        exit={{ opacity: 0, scale: 0.98, y: 10 }}
        transition={{ duration: 0.42, ease: 'easeOut' }}
      >
        <div className="glass-strong relative overflow-hidden rounded-[4px] border-gold/35">
          <div className="sprocket opacity-70" aria-hidden="true" />

          <div className="flex items-center justify-between gap-3 border-b border-gold/15 px-5 py-3 sm:px-8">
            <p className="eyebrow flex items-center gap-2.5 text-[10px] sm:text-[11px]">
              <span className="live-dot inline-block h-1.5 w-1.5 rounded-full bg-blood text-blood" aria-hidden="true" />
              Cue locked · Signature recognised
            </p>
            <button
              ref={closeRef}
              type="button"
              onClick={onClose}
              className="grid h-9 w-9 shrink-0 place-items-center rounded-full border border-gold/25 text-cream/80 transition hover:border-gold hover:text-goldlight"
              aria-label="Close dialogue cue"
            >
              <X size={17} />
            </button>
          </div>

          <div className="grid md:grid-cols-[0.82fr_1.18fr]">
            <div className="relative min-h-[220px] overflow-hidden border-b border-gold/15 bg-[#0b0908] sm:min-h-[280px] md:min-h-[440px] md:border-b-0 md:border-r">
              <img
                src={assetUrl(gesture.reference_image)}
                alt={`${gesture.actor_name} — ${gesture.display_name}`}
                className="absolute inset-0 h-full w-full object-contain"
              />
              <div
                className="absolute inset-0 bg-gradient-to-t from-void via-void/20 to-transparent md:bg-gradient-to-r md:from-transparent md:via-void/10 md:to-[#120c0d]/85"
                aria-hidden="true"
              />
              <div className="absolute inset-x-5 bottom-4 md:bottom-5">
                <p className="eyebrow text-[10px]">{gesture.actor_title ?? 'Star'}</p>
                <p className="text-[11px] font-semibold uppercase tracking-[0.2em] text-goldlight/85">
                  {gesture.movie_name}
                  {year}
                </p>
              </div>
            </div>

            <div className="flex flex-col p-6 sm:p-8 lg:p-10">
              <p className="eyebrow text-[10px] text-gold/90">{gesture.display_name}</p>
              <h2 className="poster-title gold-text shimmer-text mt-2 text-[clamp(2.7rem,6vw,4.6rem)] leading-[0.9]">
                {gesture.actor_name}
              </h2>
              <p className="mt-2 font-display text-base text-cream/70">
                {gesture.movie_name}
                {year}
              </p>

              <div className="hairline mt-5" aria-hidden="true" />

              {gesture.dialogue_text ? (
                <blockquote className="mt-5">
                  <Quote size={20} className="text-gold/50" aria-hidden="true" />
                  <p className="mt-2 font-display text-xl leading-relaxed text-cream sm:text-2xl">
                    {gesture.dialogue_text}
                  </p>
                  {gesture.dialogue_meaning ? (
                    <footer className="mt-3 text-sm leading-relaxed text-muted">
                      {gesture.dialogue_meaning}
                    </footer>
                  ) : null}
                </blockquote>
              ) : (
                <p className="mt-5 text-sm leading-relaxed text-muted">
                  Voice clip only — no on-screen dialogue text for this signature.
                </p>
              )}

              {audioState === 'none' ? (
                <p className="mt-6 flex items-start gap-2 text-xs leading-relaxed text-muted">
                  <VolumeX size={14} className="mt-0.5 shrink-0" aria-hidden="true" />
                  No audio clip is attached to this signature. The line stays on screen as a cue card.
                </p>
              ) : audioState === 'blocked' ? (
                <div className="mt-6">
                  <button type="button" onClick={replay} className="btn-gold !px-5 !py-3 text-xs">
                    <Volume2 size={15} aria-hidden="true" /> Play dialogue
                  </button>
                  <p className="mt-2 text-xs text-muted">Your browser held back autoplay. Press play to hear the line.</p>
                </div>
              ) : audioState === 'error' ? (
                <p className="mt-6 flex items-center gap-2 text-xs text-red-300">
                  <VolumeX size={14} aria-hidden="true" /> The audio clip could not be loaded. Check that the file
                  exists under frontend/public.
                </p>
              ) : (
                <div className="mt-6 flex flex-wrap items-center gap-3">
                  <Equalizer active={audioState === 'playing'} />
                  <span className="text-[11px] font-bold uppercase tracking-[0.2em] text-goldlight">
                    {audioState === 'playing' ? 'Dialogue playing' : audioState === 'ended' ? 'Line finished' : 'Cueing dialogue…'}
                  </span>
                  {audioState !== 'loading' ? (
                    <button
                      type="button"
                      onClick={replay}
                      className="inline-flex items-center gap-1.5 rounded-full border border-gold/30 bg-void/50 px-3 py-1.5 text-[10px] font-bold uppercase tracking-[0.16em] text-cream/85 transition hover:border-gold hover:text-goldlight"
                    >
                      <RotateCcw size={12} aria-hidden="true" /> {audioState === 'playing' ? 'Restart' : 'Replay'}
                    </button>
                  ) : null}
                </div>
              )}

              <div className="mt-auto flex flex-wrap gap-3 pt-7">
                <button type="button" onClick={onClose} className="btn-ghost">
                  <Camera size={15} aria-hidden="true" /> Back to camera
                </button>
                <Link to={`/gallery#gesture-${gesture.gesture_id}`} onClick={onClose} className="btn-ghost">
                  Pose guide
                </Link>
              </div>
              <p className="mt-4 text-[11px] leading-relaxed text-muted">
                To play this line again, relax the pose, wait for the cooldown, then hold it again.
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-2 border-t border-gold/15 bg-void/50 px-5 py-3 sm:px-8">
            <p className="text-[10px] font-bold uppercase tracking-[0.22em] text-gold">{headline}</p>
            <p className="text-[10px] uppercase tracking-[0.2em] text-muted">
              Confidence {percent(confidence)} · {gesture.required_frames ?? 5}-frame lock
            </p>
          </div>
          <div className="sprocket opacity-70" aria-hidden="true" />
        </div>
      </motion.div>
    </motion.div>
  );
}
