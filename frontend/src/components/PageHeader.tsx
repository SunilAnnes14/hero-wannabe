import type { ReactNode } from 'react';

interface PageHeaderProps {
  scene: string;
  eyebrow: string;
  title: ReactNode;
  lead?: ReactNode;
  aside?: ReactNode;
}

export default function PageHeader({ scene, eyebrow, title, lead, aside }: PageHeaderProps) {
  return (
    <header className="relative overflow-hidden pb-10 pt-32 md:pb-14 md:pt-40">
      <div
        className="pointer-events-none absolute -right-24 -top-24 h-[420px] w-[420px] rounded-full bg-[radial-gradient(circle,rgba(143,17,24,0.38),transparent_65%)]"
        aria-hidden="true"
      />
      <div className="relative mx-auto grid max-w-7xl gap-8 px-6 lg:grid-cols-[1fr_auto] lg:items-end lg:px-10">
        <div>
          <p className="flex flex-wrap items-center gap-3 text-[10px] font-bold uppercase tracking-[0.28em] text-gold">
            <span className="rounded-[2px] border border-gold/35 bg-gold/10 px-2 py-1">{scene}</span>
            <span className="h-px w-8 bg-gold/40" aria-hidden="true" />
            <span className="text-cream/60">{eyebrow}</span>
          </p>
          <h1 className="poster-title text-shadow-cinema mt-5 text-[clamp(2.9rem,7.2vw,6rem)] text-cream">{title}</h1>
          {lead ? (
            <p className="mt-5 max-w-2xl text-[15px] leading-relaxed text-cream/70 sm:text-base">{lead}</p>
          ) : null}
        </div>
        {aside ? <div className="lg:pb-1">{aside}</div> : null}
      </div>
      <div className="hairline absolute inset-x-0 bottom-0" aria-hidden="true" />
    </header>
  );
}
