import { Link } from 'react-router-dom';
import { ArrowRight, BrainCircuit, Camera, Layers, ScanFace, Server } from 'lucide-react';

import PageHeader from '../components/PageHeader';
import { PageTransition, Reveal } from '../components/Reveal';
import { useConfig } from '../hooks/useConfig';
import { FALLBACK_GESTURES } from '../lib/fallback';
import { formatDateTime, percent } from '../lib/format';

const PIPELINE = [
  {
    no: '01',
    icon: Camera,
    title: 'Capture in the browser',
    text: 'MediaPipe Tasks Vision runs three models on your webcam: Hand Landmarker (21 points per hand, up to two hands), Pose Landmarker (33 body points) and Face Landmarker (18 compact face anchors). It tries the GPU first and falls back to the CPU. Inference is throttled to about 10 frames per second.',
  },
  {
    no: '02',
    icon: ScanFace,
    title: 'Frames become features',
    text: 'Only landmark numbers are sent to the local FastAPI endpoint. The browser never uploads video or images. Positions are scaled into image-height units and divided by shoulder width, so distance from the camera and where you stand do not matter.',
  },
  {
    no: '03',
    icon: Layers,
    title: 'A 66-number pose signature',
    text: 'The shared Python extractor (ml/features.py) reads hand shapes, arm angles, and where each hand sits relative to the face and shoulders. Head tilt is measured from the eye line and compared with the shoulder line, so ordinary head movement does not pass for the Thuppakki neck tilt.',
  },
  {
    no: '04',
    icon: BrainCircuit,
    title: 'The Random Forest calls it',
    text: 'A scikit-learn Random Forest with 400 trees scores the frame against the four signatures plus an unknown class. Each gesture has its own confidence threshold, and the API rejects low-confidence, unknown or unmapped reads.',
  },
  {
    no: '05',
    icon: Server,
    title: 'Five frames, then the cue',
    text: 'The browser locks a gesture only after five agreeing frames above threshold and releases it after three misses. A locked signature triggers its dialogue once, then rests for a per-gesture cooldown. Holding the same pose does not fire twice.',
  },
];

const CONFIG_FIELDS = [
  { field: 'gesture_id', note: 'Unique id used in links and the dataset.' },
  { field: 'actor_name', note: 'Star shown on the cue card.' },
  { field: 'movie_name', note: 'Film title (with optional movie_year and actor_title).' },
  { field: 'gesture_description', note: 'Short description shown in the gallery.' },
  { field: 'model_class', note: 'Label the classifier learns for this pose.' },
  { field: 'dialogue_audio', note: 'Path under frontend/public, e.g. /audio/rajini_dialogue.mp3.' },
  { field: 'reference_image', note: 'Poster or pose reference under frontend/public.' },
  { field: 'confidence_threshold', note: 'Minimum probability before the pose counts (0.70–0.74 here).' },
];

const STACK = [
  'React 19',
  'Vite',
  'Tailwind CSS',
  'Framer Motion',
  'MediaPipe Tasks Vision',
  'FastAPI',
  'scikit-learn',
  'NumPy',
  'joblib',
];

export default function AboutPage() {
  const { config } = useConfig();
  const gestures = config?.gestures ?? FALLBACK_GESTURES;
  const model = config?.model ?? null;

  return (
    <PageTransition>
      <PageHeader
        scene="Scene 07"
        eyebrow="About"
        title={
          <>
            Behind the curtain.
            <br />
            <span className="gold-text shimmer-text">Under the hood.</span>
          </>
        }
        lead="A local-first gesture stage: MediaPipe landmarks in your browser, a small FastAPI service, and a Random Forest trained in Python. No cloud, no hardcoded detections, no random dialogue."
      />

      <section className="mx-auto max-w-7xl px-6 pb-24 lg:px-10">
        {/* Idea + pipeline */}
        <div className="grid gap-12 lg:grid-cols-[0.82fr_1.18fr] lg:gap-16">
          <Reveal>
            <p className="eyebrow">The idea</p>
            <h2 className="section-title mt-4 text-3xl leading-tight sm:text-4xl">
              Perform the gesture. AI recognises the star. The iconic dialogue plays.
            </h2>
            <div className="mt-5 space-y-4 text-[15px] leading-relaxed text-cream/75">
              <p>
                KOLLYWOOD AI reads your body from a webcam and maps four Tamil-cinema signature poses to their
                stars, films and lines. Every trigger comes from a trained classifier plus multi-frame
                verification; nothing is faked or scheduled.
              </p>
              <p>
                The camera work stays on your machine. Video is processed in the browser, only landmark numbers
                reach the local API, and the dataset and leaderboard are plain files under{' '}
                <span className="text-cream/90">backend/data</span>.
              </p>
            </div>
            <div className="mt-6 flex flex-wrap gap-2">
              {STACK.map((tech) => (
                <span key={tech} className="chip">
                  {tech}
                </span>
              ))}
            </div>
            <div className="mt-8 flex flex-wrap gap-3">
              <Link to="/live" className="btn-gold">
                <Camera size={15} aria-hidden="true" /> Open the live stage
              </Link>
              <Link to="/dataset" className="btn-ghost">
                Train it on your poses
              </Link>
            </div>
          </Reveal>

          <div className="border-b border-gold/10">
            <p className="eyebrow pb-4">How a pose becomes a dialogue</p>
            {PIPELINE.map((step, index) => {
              const Icon = step.icon;
              return (
                <Reveal key={step.no} delay={0.04 * index}>
                  <div className="group grid grid-cols-[52px_1fr] gap-4 border-t border-gold/10 py-5 sm:grid-cols-[76px_1fr] sm:gap-6">
                    <span className="font-poster text-4xl leading-none text-gold/40 transition group-hover:text-gold sm:text-5xl">
                      {step.no}
                    </span>
                    <div>
                      <h3 className="flex items-center gap-2.5 font-display text-lg font-bold text-cream">
                        <Icon size={17} className="shrink-0 text-gold" aria-hidden="true" /> {step.title}
                      </h3>
                      <p className="mt-2 text-sm leading-relaxed text-cream/70">{step.text}</p>
                    </div>
                  </div>
                </Reveal>
              );
            })}
          </div>
        </div>

        {/* Signatures + config */}
        <div className="mt-20 grid gap-10 lg:grid-cols-[1.2fr_0.8fr] lg:gap-14">
          <Reveal>
            <p className="eyebrow">The cast</p>
            <h2 className="section-title mt-4 text-3xl sm:text-4xl">Signatures in the config.</h2>
            <div className="mt-6 overflow-x-auto rounded-[4px] border border-gold/15 bg-coal/70">
              <table className="w-full min-w-[640px] text-left text-xs">
                <thead>
                  <tr className="border-b border-gold/15 text-[9px] uppercase tracking-[0.16em] text-muted">
                    <th className="px-4 py-3 font-bold">Signature</th>
                    <th className="px-3 py-3 font-bold">Model class</th>
                    <th className="px-3 py-3 font-bold">Actor · film</th>
                    <th className="px-3 py-3 text-right font-bold">Lock</th>
                    <th className="px-3 py-3 text-right font-bold">Frames</th>
                    <th className="px-3 py-3 text-right font-bold">Cooldown</th>
                    <th className="px-4 py-3 text-right font-bold">Model</th>
                  </tr>
                </thead>
                <tbody>
                  {gestures.map((gesture) => (
                    <tr key={gesture.gesture_id} className="border-b border-gold/10 last:border-b-0">
                      <td className="px-4 py-3">
                        <span className="font-display text-sm font-semibold text-cream">
                          {gesture.display_name}
                        </span>
                        {gesture.is_custom ? (
                          <span className="ml-2 rounded-[2px] border border-gold/30 px-1.5 py-0.5 text-[9px] font-bold uppercase tracking-[0.12em] text-gold">
                            Custom
                          </span>
                        ) : null}
                      </td>
                      <td className="px-3 py-3 font-mono text-[11px] text-cream/65">{gesture.model_class}</td>
                      <td className="px-3 py-3 text-cream/80">
                        {gesture.actor_name}
                        <span className="block text-[11px] text-muted">
                          {gesture.movie_name}
                          {gesture.movie_year ? ` · ${gesture.movie_year}` : ''}
                        </span>
                      </td>
                      <td className="px-3 py-3 text-right tabular-nums text-cream/80">
                        {percent(gesture.confidence_threshold)}
                      </td>
                      <td className="px-3 py-3 text-right tabular-nums text-cream/80">
                        {gesture.required_frames ?? 5}
                      </td>
                      <td className="px-3 py-3 text-right tabular-nums text-cream/80">
                        {gesture.cooldown_seconds ?? 10}s
                      </td>
                      <td className="px-4 py-3 text-right">
                        <span
                          className={`text-[10px] font-bold uppercase tracking-[0.12em] ${
                            gesture.trained === false ? 'text-red-300' : 'text-goldlight'
                          }`}
                        >
                          {gesture.trained === false ? 'Not trained' : 'In model'}
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <p className="mt-3 text-[11px] leading-relaxed text-muted">
              Edit <span className="text-cream/80">backend/config/gestures.json</span> to change any mapping,
              threshold, instructions, dialogue or audio path, then restart the API. Custom signatures added
              through Dataset Collection are stored beside it and can be edited the same way.
            </p>
          </Reveal>

          <Reveal delay={0.06}>
            <p className="eyebrow">Config fields</p>
            <h2 className="section-title mt-4 text-3xl sm:text-4xl">Change the script.</h2>
            <dl className="mt-6 space-y-3.5">
              {CONFIG_FIELDS.map((item) => (
                <div key={item.field} className="border-b border-gold/10 pb-3.5">
                  <dt className="font-mono text-xs text-goldlight">{item.field}</dt>
                  <dd className="mt-1 text-sm leading-relaxed text-cream/70">{item.note}</dd>
                </div>
              ))}
            </dl>
            <p className="mt-4 text-[11px] leading-relaxed text-muted">
              Optional keys: instructions, dialogue_text, dialogue_meaning, required_frames, cooldown_seconds,
              actor_title, movie_year, accent, detected_headline.
            </p>
          </Reveal>
        </div>

        {/* Honest notes */}
        <div className="mt-20 grid gap-8 lg:grid-cols-[1.08fr_0.92fr] lg:gap-12">
          <Reveal>
            <p className="eyebrow">Honest notes</p>
            <h2 className="section-title mt-4 text-3xl sm:text-4xl">What is real, and what is a placeholder.</h2>
            <ul className="mt-6 space-y-5">
              <li className="border-l-2 border-gold/50 pl-4">
                <h3 className="font-display text-base font-bold text-cream">
                  The bundled model is a synthetic bootstrap.
                </h3>
                <p className="mt-1.5 text-sm leading-relaxed text-cream/70">
                  It learns 600 synthetic landmark frames per class from{' '}
                  <span className="text-cream/85">ml/synth.py</span>. Its holdout accuracy is measured on
                  held-out frames from that same synthetic mix. Real webcam poses are noisier, so live accuracy
                  is unverified until you collect real samples in Dataset Collection and retrain. Real samples
                  are weighted 4× more than synthetic ones.
                </p>
              </li>
              <li className="border-l-2 border-gold/50 pl-4">
                <h3 className="font-display text-base font-bold text-cream">
                  Dialogue clips are supplied audio.
                </h3>
                <p className="mt-1.5 text-sm leading-relaxed text-cream/70">
                  The Rajini, Ajith, Kamal and Vijay clips under{' '}
                  <span className="text-cream/85">frontend/public/audio</span> are real film audio supplied by
                  the project owner. All four actors use real clips. They are not free stock: confirm you have the
                  rights before any public or commercial use. On-screen dialogue text is set for Rajini, Ajith and
                  Kamal; Vijay plays voice only.
                </p>
              </li>
              <li className="border-l-2 border-gold/50 pl-4">
                <h3 className="font-display text-base font-bold text-cream">
                  Film and dialogue mappings are editable.
                </h3>
                <p className="mt-1.5 text-sm leading-relaxed text-cream/70">
                  Ajith Kumar&apos;s dance pose is mapped to Billa 2 as an example. Change the actor, film and
                  audio clip in the config to match the moment you want.
                </p>
              </li>
              <li className="border-l-2 border-gold/50 pl-4">
                <h3 className="font-display text-base font-bold text-cream">
                  Reference photos are supplied stills.
                </h3>
                <p className="mt-1.5 text-sm leading-relaxed text-cream/70">
                  The actor photos under <span className="text-cream/85">frontend/public/images</span> are
                  reference stills added by the project owner. They are not free stock. Before any public or
                  commercial use, confirm you have the rights, or replace them keeping the same file names or
                  updating <span className="text-cream/85">reference_image</span>.
                </p>
              </li>
              <li className="border-l-2 border-gold/50 pl-4">
                <h3 className="font-display text-base font-bold text-cream">
                  Custom gestures need real samples.
                </h3>
                <p className="mt-1.5 text-sm leading-relaxed text-cream/70">
                  A custom signature joins training only after at least 5 real webcam samples. Custom
                  signatures have no generated audio, so their dialogue appears as a text cue card.
                </p>
              </li>
            </ul>
          </Reveal>

          <Reveal delay={0.06}>
            <p className="eyebrow">Model snapshot</p>
            {model ? (
              <div className="glass-strong mt-4 rounded-[4px] p-5 sm:p-6">
                <p className="text-[10px] font-bold uppercase tracking-[0.22em] text-gold">
                  {model.model_type}
                </p>
                <dl className="mt-4 space-y-3 text-sm">
                  <div className="flex justify-between gap-4 border-b border-gold/10 pb-2.5">
                    <dt className="text-muted">Estimator</dt>
                    <dd className="text-right text-cream/90">{model.n_estimators} trees</dd>
                  </div>
                  <div className="flex justify-between gap-4 border-b border-gold/10 pb-2.5">
                    <dt className="text-muted">Features</dt>
                    <dd className="text-cream/90">{model.feature_count}</dd>
                  </div>
                  <div className="flex justify-between gap-4 border-b border-gold/10 pb-2.5">
                    <dt className="text-muted">Synthetic samples</dt>
                    <dd className="text-cream/90">{model.synthetic_samples}</dd>
                  </div>
                  <div className="flex justify-between gap-4 border-b border-gold/10 pb-2.5">
                    <dt className="text-muted">Real samples used</dt>
                    <dd className="text-cream/90">{model.real_samples_used}</dd>
                  </div>
                  <div className="flex justify-between gap-4 border-b border-gold/10 pb-2.5">
                    <dt className="text-muted">Holdout accuracy</dt>
                    <dd className="text-goldlight">{percent(model.holdout_accuracy, 1)}</dd>
                  </div>
                  <div className="flex justify-between gap-4 border-b border-gold/10 pb-2.5">
                    <dt className="text-muted">Macro F1</dt>
                    <dd className="text-goldlight">{model.holdout_macro_f1.toFixed(3)}</dd>
                  </div>
                  <div className="flex justify-between gap-4">
                    <dt className="text-muted">Trained</dt>
                    <dd className="text-right text-cream/90">{formatDateTime(model.trained_at)}</dd>
                  </div>
                </dl>
                <p className="mt-4 text-[11px] leading-relaxed text-muted">{model.notes}</p>
                {model.real_holdout_accuracy === null ? (
                  <p className="mt-2 text-[11px] leading-relaxed text-muted">
                    Real-webcam holdout: none yet ({model.real_holdout_n} real frames held out). Collect samples
                    and retrain to measure it.
                  </p>
                ) : (
                  <p className="mt-2 text-[11px] leading-relaxed text-muted">
                    Real-webcam holdout: {percent(model.real_holdout_accuracy, 1)} over {model.real_holdout_n}{' '}
                    frames.
                  </p>
                )}
              </div>
            ) : (
              <div className="mt-4 rounded-[4px] border border-gold/15 bg-coal/60 p-5 text-sm leading-relaxed text-muted">
                Model metadata is unavailable while the local API is offline. Start the FastAPI backend on port
                8000 to see the live numbers, or read{' '}
                <span className="text-cream/80">backend/models/model_metadata.json</span>.
              </div>
            )}

            <div className="mt-6 rounded-[4px] border border-gold/15 bg-coal/60 p-5">
              <p className="eyebrow text-[10px] text-muted">Run it locally</p>
              <ol className="mt-3 space-y-2 text-sm leading-relaxed text-cream/75">
                <li>
                  <span className="font-mono text-xs text-goldlight">python ml/train_model.py</span> — optional
                  retrain from the command line.
                </li>
                <li>
                  <span className="font-mono text-xs text-goldlight">
                    python -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000
                  </span>{' '}
                  — start the API.
                </li>
                <li>
                  <span className="font-mono text-xs text-goldlight">cd frontend && npm run dev</span> — open
                  the app on port 5173.
                </li>
              </ol>
              <Link
                to="/challenge"
                className="mt-4 inline-flex min-h-[44px] items-center gap-2 text-[11px] font-bold uppercase tracking-[0.18em] text-goldlight transition hover:text-gold"
              >
                Take the challenge <ArrowRight size={13} aria-hidden="true" />
              </Link>
            </div>
          </Reveal>
        </div>
      </section>
    </PageTransition>
  );
}
