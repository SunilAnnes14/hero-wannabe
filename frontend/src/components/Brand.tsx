import { Film } from 'lucide-react';

/** Wordmark used in the navbar and footer. */
export default function Brand() {
  return (
    <span className="flex items-center gap-3">
      <span className="relative grid h-10 w-10 shrink-0 place-items-center rounded-full border border-yellow/50 bg-navydeep">
        <Film size={17} className="text-yellow" strokeWidth={1.6} aria-hidden="true" />
      </span>
      <span className="flex flex-col leading-none">
        <span className="font-display text-[1.5rem] font-extrabold tracking-tight text-cream">
          KOLLYWOOD <span className="font-script text-yellow">AI</span>
        </span>
        <span className="mt-0.5 text-[11px] font-bold uppercase tracking-[0.34em] text-muted">Cinema gesture lab</span>
      </span>
    </span>
  );
}
