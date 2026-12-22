import type { ReactNode } from 'react';
import { CircleAlert, LoaderCircle, ScanFace } from 'lucide-react';

import type { GestureEngine } from '../hooks/useGestureEngine';

interface CameraStageProps {
  engine: GestureEngine;
  idleTitle?: string;
  idleHint?: string;
  showGuidance?: boolean;
  children?: ReactNode;
}

function TrackDot({ on, label }: { on: boolean; label: string }) {
  return (
    <span
      className={`inline-flex items-center gap-1.5 text-[10px] font-bold uppercase tracking-[0.14em] ${
        on ? 'text-cream' : 'text-cream/40'
      }`}
    >
      <span className={`h-1.5 w-1.5 rounded-full ${on ? 'bg-gold' : 'bg-cream/25'}`} aria-hidden="true" />
      {label}
    </span>
  );
}

/**
 * Shared camera viewport: video + mirrored landmark canvas, viewfinder chrome,
 * idle / starting / error states and the tracking guidance line.
 * The video and canvas elements stay mounted so the engine can attach to them.
 */
export default function CameraStage({
  engine,
  idleTitle = 'The stage is dark',
  idleHint = 'Press Start Camera to step into the frame. Video never leaves this device; only landmark numbers go to the local API.',
  showGuidance = true,
  children,
}: CameraStageProps) {
  const running = engine.cameraState === 'running';
  const starting = engine.cameraState === 'starting';
  const failed = engine.cameraState === 'error';
  const tracking = engine.state.tracking;

  return (
    <div className="relative aspect-video w-full overflow-hidden rounded-[4px] border border-gold/25 bg-black shadow-[0_36px_90px_-50px_rgba(0,0,0,1)]">
      {!running ? (
        <div className="absolute inset-0" aria-hidden="true">
          <img src="/images/hero-bg.jpg" alt="" className="h-full w-full object-cover opacity-40" />
          <div className="absolute inset-0 bg-gradient-to-t from-void via-void/60 to-void/35" />
        </div>
      ) : null}

      <video
        ref={engine.videoRef}
        className={`mirror absolute inset-0 h-full w-full object-cover transition-opacity duration-500 ${
          running ? 'opacity-100' : 'opacity-0'
        }`}
        muted
        playsInline
        autoPlay
        aria-label="Live camera preview"
      />
      <canvas
        ref={engine.canvasRef}
        className={`mirror pointer-events-none absolute inset-0 h-full w-full object-cover transition-opacity duration-500 ${
          running ? 'opacity-100' : 'opacity-0'
        }`}
        aria-hidden="true"
      />

      {running ? (
        <div className="pointer-events-none absolute inset-0 overflow-hidden" aria-hidden="true">
          <div className="scan-beam absolute inset-x-0 h-px bg-gradient-to-r from-transparent via-goldlight/80 to-transparent shadow-[0_0_18px_3px_rgba(224,170,69,0.45)]" />
          <div className="absolute inset-0 bg-[radial-gradient(120%_95%_at_50%_45%,transparent_55%,rgba(5,5,6,0.55)_100%)]" />
        </div>
      ) : null}

      {/* Viewfinder corners */}
      <div className="pointer-events-none absolute inset-3 sm:inset-4" aria-hidden="true">
        <span className="absolute left-0 top-0 h-6 w-6 border-l-2 border-t-2 border-gold/60" />
        <span className="absolute right-0 top-0 h-6 w-6 border-r-2 border-t-2 border-gold/60" />
        <span className="absolute bottom-0 left-0 h-6 w-6 border-b-2 border-l-2 border-gold/60" />
        <span className="absolute bottom-0 right-0 h-6 w-6 border-b-2 border-r-2 border-gold/60" />
      </div>

      {/* Status chips */}
      <div className="pointer-events-none absolute inset-x-0 top-0 flex items-start justify-between gap-2 p-4 sm:p-5">
        <span className="chip bg-void/75 backdrop-blur">
          {running ? (
            <>
              <span className="live-dot inline-block h-1.5 w-1.5 rounded-full bg-blood text-blood" aria-hidden="true" />
              Live
            </>
          ) : starting ? (
            'Opening camera'
          ) : failed ? (
            'Camera error'
          ) : (
            'Standby'
          )}
        </span>
        {running ? (
          <span className="chip hidden items-center gap-2.5 bg-void/75 backdrop-blur sm:inline-flex">
            <TrackDot on={tracking.face} label="Face" />
            <TrackDot on={tracking.pose} label="Body" />
            <TrackDot on={tracking.hands > 0} label={tracking.hands > 1 ? `Hands ${tracking.hands}` : 'Hand'} />
          </span>
        ) : null}
      </div>

      {!running ? (
        <div className="absolute inset-0 grid place-items-center px-6 pb-8 pt-14 text-center">
          {failed ? (
            <div className="max-w-md">
              <CircleAlert size={30} strokeWidth={1.5} className="mx-auto text-red-300" aria-hidden="true" />
              <p className="mt-3 font-display text-lg font-bold text-cream">The camera did not open</p>
              <p className="mt-2 text-sm leading-relaxed text-cream/75">
                {engine.error ?? 'Check the camera permission in your browser, then try again.'}
              </p>
            </div>
          ) : starting ? (
            <div>
              <LoaderCircle size={28} className="mx-auto animate-spin text-gold" aria-hidden="true" />
              <p className="mt-3 font-display text-base font-semibold text-cream">Opening the curtain…</p>
              <p className="mt-1 text-xs text-muted">Allow camera access if your browser asks.</p>
            </div>
          ) : (
            <div className="max-w-md">
              <span className="mx-auto grid h-14 w-14 place-items-center rounded-full border border-gold/40 bg-void/50">
                <ScanFace size={24} strokeWidth={1.5} className="text-goldlight" aria-hidden="true" />
              </span>
              <p className="mt-4 font-display text-xl font-bold text-cream">{idleTitle}</p>
              <p className="mt-2 text-sm leading-relaxed text-cream/65">{idleHint}</p>
            </div>
          )}
        </div>
      ) : null}

      {children}

      {showGuidance && running ? (
        <div className="pointer-events-none absolute inset-x-0 bottom-0 bg-gradient-to-t from-void via-void/70 to-transparent px-4 pb-4 pt-12 sm:px-5">
          <p className="flex max-w-2xl items-start gap-2 text-xs leading-relaxed text-cream/90 sm:text-[13px]">
            <ScanFace size={15} className="mt-0.5 shrink-0 text-gold" aria-hidden="true" />
            <span>{tracking.guidance}</span>
          </p>
        </div>
      ) : null}
    </div>
  );
}
