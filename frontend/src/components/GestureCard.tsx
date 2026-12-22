import { Link } from 'react-router-dom';
import { ArrowUpRight } from 'lucide-react';

import { assetUrl } from '../lib/api';
import { pad2, percent } from '../lib/format';
import type { GestureConfig } from '../types';

interface GestureCardProps {
  gesture: GestureConfig;
  index: number;
}

/** Poster-style card used on the home page. Links to the gallery entry. */
export default function GestureCard({ gesture, index }: GestureCardProps) {
  const year = gesture.movie_year ? ` · ${gesture.movie_year}` : '';
  return (
    <Link
      to={`/gallery#gesture-${gesture.gesture_id}`}
      className="group block rounded-[4px] focus-visible:outline-none"
      aria-label={`${gesture.display_name} — ${gesture.actor_name}. Open in the gallery.`}
    >
      <article className="relative overflow-hidden rounded-[4px] border border-gold/15 bg-coal transition duration-500 group-hover:border-gold/55 group-hover:shadow-[0_34px_80px_-44px_rgba(224,170,69,0.5)] group-focus-visible:border-gold">
        <div className="relative aspect-[5/4] overflow-hidden bg-[#0b0908]">
          <img
            src={assetUrl(gesture.reference_image)}
            alt={`${gesture.display_name} pose reference for ${gesture.actor_name}`}
            loading="lazy"
            className="h-full w-full object-contain transition duration-[1.1s] ease-out group-hover:scale-[1.06]"
          />
          <div className="absolute inset-0 bg-gradient-to-t from-void via-void/30 to-transparent" aria-hidden="true" />
          <div className="absolute inset-x-0 top-0 flex items-start justify-between p-4">
            <span className="font-poster text-2xl leading-none text-goldlight/90 drop-shadow-[0_2px_8px_rgba(0,0,0,0.8)]">
              {pad2(index + 1)}
            </span>
            <span className="rounded-[2px] border border-gold/30 bg-void/65 px-2 py-1 text-[9px] font-bold uppercase tracking-[0.2em] text-goldlight backdrop-blur">
              {gesture.actor_title ?? 'Star'}
            </span>
          </div>
          <div className="absolute inset-x-0 bottom-0 p-4 sm:p-5">
            <p className="text-[10px] font-bold uppercase tracking-[0.24em] text-gold">
              {gesture.movie_name}
              {year}
            </p>
            <h3 className="poster-title text-shadow-cinema mt-1 text-3xl text-cream sm:text-4xl">
              {gesture.actor_name}
            </h3>
          </div>
        </div>
        <div className="flex items-center justify-between gap-3 border-t border-gold/10 px-4 py-3.5">
          <div className="min-w-0">
            <p className="truncate font-display text-sm font-semibold text-goldlight">{gesture.display_name}</p>
            <p className="mt-0.5 text-[11px] text-muted">
              Locks at {percent(gesture.confidence_threshold)} · {gesture.required_frames ?? 5} frames
            </p>
          </div>
          <ArrowUpRight
            size={18}
            className="shrink-0 text-gold transition duration-300 group-hover:-translate-y-0.5 group-hover:translate-x-0.5"
            aria-hidden="true"
          />
        </div>
      </article>
    </Link>
  );
}
