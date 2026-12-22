import { useEffect, useRef, useState } from 'react';
import { Link, useLocation } from 'react-router-dom';
import { Camera, LoaderCircle, RefreshCw, Volume2, VolumeX } from 'lucide-react';

import Notice from '../components/Notice';
import PageHeader from '../components/PageHeader';
import { PageTransition, Reveal } from '../components/Reveal';
import { useConfig } from '../hooks/useConfig';
import { assetUrl } from '../lib/api';
import { FALLBACK_GESTURES } from '../lib/fallback';
import { pad2, percent } from '../lib/format';

function AudioPreview({ url, placeholder = false }: { url: string; placeholder?: boolean }) {
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const [state, setState] = useState<'idle' | 'playing' | 'blocked' | 'error'>('idle');

  useEffect(() => {
    return () => {
      audioRef.current?.pause();
      audioRef.current = null;
    };
  }, []);

  const toggle = () => {
    if (state === 'playing') {
      audioRef.current?.pause();
      setState('idle');
      return;
    }
    let audio = audioRef.current;
    if (!audio) {
      audio = new Audio(url);
      audioRef.current = audio;
      audio.addEventListener('ended', () => setState('idle'));
      audio.addEventListener('error', () => setState('error'));
    }
    if (audio.ended) audio.currentTime = 0;
    audio
      .play()
      .then(() => setState('playing'))
      .catch((error: unknown) => {
        setState(error instanceof DOMException && error.name === 'NotAllowedError' ? 'blocked' : 'error');
      });
  };

  return (
    <div className="mt-3 flex flex-wrap items-center gap-2.5">
      <button
        type="button"
        onClick={toggle}
        className="inline-flex min-h-[44px] items-center gap-2 rounded-full border border-gold/30 bg-void/60 px-3 py-2.5 text-[10px] font-bold uppercase tracking-[0.16em] text-goldlight transition hover:border-gold hover:bg-gold/10"
      >
        {state === 'playing' ? (
          <VolumeX size={13} aria-hidden="true" />
        ) : (
          <Volume2 size={13} aria-hidden="true" />
        )}
        {state === 'playing' ? 'Pause line' : 'Play sample line'}
      </button>
      <span className="text-[10px] uppercase tracking-[0.16em] text-muted">
        {placeholder ? 'Placeholder voice clip' : 'Dialogue clip'}
      </span>
      {state === 'blocked' ? (
        <span className="text-[11px] text-red-300">Your browser blocked playback. Press play again.</span>
      ) : null}
      {state === 'error' ? <span className="text-[11px] text-red-300">The clip could not be played.</span> : null}
    </div>
  );
}

export default function GalleryPage() {
  const location = useLocation();
  const { config, loading: configLoading, error: configError, reload } = useConfig();
  const gestures = config ? config.gestures : FALLBACK_GESTURES;
  const usingFallback = !config && !configLoading;
  const untrainedCount = config ? gestures.filter((gesture) => gesture.trained === false).length : 0;
  const trainedCount = config ? gestures.filter((gesture) => gesture.trained !== false).length : null;

  // Scroll to #gesture-<id> after the route transition has settled.
  useEffect(() => {
    if (!location.hash) return;
    const id = decodeURIComponent(location.hash.slice(1));
    const timer = window.setTimeout(() => {
      const element = document.getElementById(id);
      if (element) element.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }, 260);
    return () => window.clearTimeout(timer);
  }, [location.hash, gestures.length, configLoading]);

  return (
    <PageTransition>
      <PageHeader
        scene="Scene 03"
        eyebrow="The lookbook"
        title={
          <>
            Every signature,
            <br />
            <span className="gold-text shimmer-text">frame by frame.</span>
          </>
        }
        lead="Study the reference, copy the steps, then take the pose to the live stage. A recognised signature unlocks its film line."
        aside={
          <dl className="flex gap-8">
            <div>
              <dt className="text-[10px] font-bold uppercase tracking-[0.22em] text-muted">Signatures</dt>
              <dd className="poster-title mt-1 text-4xl leading-none text-goldlight">{pad2(gestures.length)}</dd>
            </div>
            <div>
              <dt className="text-[10px] font-bold uppercase tracking-[0.22em] text-muted">In the model</dt>
              <dd className="poster-title mt-1 text-4xl leading-none text-goldlight">
                {trainedCount === null ? '—' : pad2(trainedCount)}
              </dd>
            </div>
          </dl>
        }
      />

      <section className="mx-auto max-w-7xl px-6 pb-24 lg:px-10">
        {configError && usingFallback ? (
          <Notice
            tone="warn"
            title="Showing the bundled lookbook"
            className="mb-8"
            action={
              <button type="button" className="btn-ghost !px-3.5 !py-2 text-[11px]" onClick={() => void reload()}>
                <RefreshCw size={13} aria-hidden="true" /> Retry API
              </button>
            }
          >
            The API is offline, so custom signatures and training status are unavailable. {configError}
          </Notice>
        ) : null}

        {configLoading && !config ? (
          <div className="flex items-center gap-3 py-10 text-sm text-muted">
            <LoaderCircle size={16} className="animate-spin text-gold" aria-hidden="true" /> Loading the
            lookbook…
          </div>
        ) : null}

        {untrainedCount > 0 ? (
          <Notice tone="info" className="mb-8">
            {untrainedCount === 1 ? 'One signature is' : `${untrainedCount} signatures are`} not in the current
            model yet. Collect at least 5 samples for {untrainedCount === 1 ? 'it' : 'each'} in Dataset
            Collection and press Train Model to bring {untrainedCount === 1 ? 'it' : 'them'} on stage.
          </Notice>
        ) : null}

        <div className="space-y-8">
          {gestures.map((gesture, index) => {
            const odd = index % 2 === 1;
            const year = gesture.movie_year ? ` (${gesture.movie_year})` : '';
            return (
              <Reveal key={gesture.gesture_id} delay={0.03 * Math.min(index, 4)}>
                <article
                  id={`gesture-${gesture.gesture_id}`}
                  className="scroll-mt-28 overflow-hidden rounded-[4px] border border-gold/15 bg-coal/80"
                >
                  <div className="grid lg:grid-cols-2">
                    <div
                      className={`relative min-h-[280px] overflow-hidden bg-[#0b0908] sm:min-h-[360px] lg:min-h-[470px] ${
                        odd ? 'lg:order-2' : ''
                      }`}
                    >
                      <img
                        src={assetUrl(gesture.reference_image)}
                        alt={`${gesture.actor_name} — ${gesture.display_name} pose reference`}
                        loading="lazy"
                        className="absolute inset-0 h-full w-full object-contain"
                      />
                      <div
                        className="absolute inset-0 bg-gradient-to-t from-void via-void/30 to-void/10"
                        aria-hidden="true"
                      />
                      <div className="absolute left-5 top-5 flex flex-wrap items-center gap-2">
                        <span className="rounded-[2px] border border-gold/30 bg-void/70 px-2 py-1 font-poster text-lg leading-none text-gold backdrop-blur">
                          {pad2(index + 1)}
                        </span>
                        {gesture.is_custom ? <span className="chip bg-void/70 backdrop-blur">Custom</span> : null}
                        {gesture.trained === false ? (
                          <span className="chip border-blood/60 bg-crimson/35 text-red-100 backdrop-blur">
                            Not in model yet
                          </span>
                        ) : null}
                      </div>
                      <div className="absolute inset-x-5 bottom-5">
                        <p className="eyebrow text-[10px]">{gesture.actor_title ?? 'Signature'}</p>
                        <p className="poster-title text-shadow-cinema mt-1 text-4xl text-cream sm:text-5xl">
                          {gesture.actor_name}
                        </p>
                        <p className="mt-1 text-[11px] font-semibold uppercase tracking-[0.2em] text-goldlight/85">
                          {gesture.movie_name}
                          {year}
                        </p>
                      </div>
                    </div>

                    <div className={`flex flex-col p-6 sm:p-8 lg:p-10 ${odd ? 'lg:order-1' : ''}`}>
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="eyebrow">{gesture.display_name}</span>
                        <span className="chip">Lock {percent(gesture.confidence_threshold)}</span>
                        <span className="chip">{gesture.required_frames ?? 5} frames</span>
                        <span className="chip">{gesture.cooldown_seconds ?? 10}s cooldown</span>
                      </div>

                      <p className="mt-4 text-[15px] leading-relaxed text-cream/80">{gesture.gesture_description}</p>

                      <div className="mt-6">
                        <p className="eyebrow text-[10px] text-muted">The steps</p>
                        <ol className="mt-3 space-y-2.5">
                          {gesture.instructions.map((step, stepIndex) => (
                            <li key={stepIndex} className="flex gap-3 text-sm leading-relaxed text-cream/85">
                              <span className="font-poster text-lg leading-none text-gold">
                                {pad2(stepIndex + 1)}
                              </span>
                              <span>{step}</span>
                            </li>
                          ))}
                        </ol>
                      </div>

                      {gesture.dialogue_text || gesture.dialogue_audio ? (
                        <div className="mt-7 border-l-2 border-gold/50 pl-4">
                          <p className="eyebrow text-[10px] text-muted">The line</p>
                          {gesture.dialogue_text ? (
                            <>
                              <p className="mt-1.5 font-display text-lg leading-snug text-cream">
                                “{gesture.dialogue_text}”
                              </p>
                              {gesture.dialogue_meaning ? (
                                <p className="mt-1 text-xs leading-relaxed text-muted">
                                  {gesture.dialogue_meaning}
                                </p>
                              ) : null}
                            </>
                          ) : (
                            <p className="mt-1.5 text-sm leading-relaxed text-muted">
                              Voice clip only. Press play to hear the dialogue.
                            </p>
                          )}
                          {gesture.dialogue_audio ? (
                            <AudioPreview
                              url={assetUrl(gesture.dialogue_audio)}
                              placeholder={gesture.dialogue_audio_placeholder === true}
                            />
                          ) : (
                            <p className="mt-2 text-xs leading-relaxed text-muted">
                              No audio clip for this signature. The line appears as a cue card.
                            </p>
                          )}
                        </div>
                      ) : null}

                      <div className="mt-auto flex flex-wrap items-center gap-3 pt-8">
                        <Link
                          to={`/live?gesture=${encodeURIComponent(gesture.gesture_id)}`}
                          className="btn-gold"
                        >
                          <Camera size={15} aria-hidden="true" /> Try this gesture
                        </Link>
                        <span className="max-w-[220px] text-xs leading-relaxed text-muted">
                          Opens the live stage with these steps beside the camera.
                        </span>
                      </div>
                    </div>
                  </div>
                </article>
              </Reveal>
            );
          })}
        </div>

        <div className="mt-14 flex flex-col items-start justify-between gap-5 border-t border-gold/15 pt-8 sm:flex-row sm:items-center">
          <p className="max-w-md text-sm leading-relaxed text-muted">
            Have a move of your own? Create a custom signature, capture it in the studio, then train the model
            from the browser.
          </p>
          <div className="flex flex-wrap gap-3">
            <Link to="/dataset" className="btn-ghost">
              Create a custom gesture
            </Link>
            <Link to="/live" className="btn-gold">
              <Camera size={15} aria-hidden="true" /> Open the live stage
            </Link>
          </div>
        </div>
      </section>
    </PageTransition>
  );
}
