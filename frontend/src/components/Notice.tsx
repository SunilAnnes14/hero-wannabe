import { CircleAlert, CircleCheck, Info, TriangleAlert } from 'lucide-react';
import type { ReactNode } from 'react';

type Tone = 'error' | 'success' | 'info' | 'warn';

const STYLES: Record<Tone, { box: string; icon: typeof Info; iconClass: string }> = {
  error: { box: 'border-blood/45 bg-crimson/15', icon: CircleAlert, iconClass: 'text-red-300' },
  success: { box: 'border-gold/45 bg-gold/10', icon: CircleCheck, iconClass: 'text-gold' },
  info: { box: 'border-gold/20 bg-white/[0.025]', icon: Info, iconClass: 'text-gold/90' },
  warn: { box: 'border-bronze/50 bg-[#2a1a08]/60', icon: TriangleAlert, iconClass: 'text-goldlight' },
};

interface NoticeProps {
  tone?: Tone;
  title?: ReactNode;
  children?: ReactNode;
  action?: ReactNode;
  className?: string;
}

export default function Notice({ tone = 'info', title, children, action, className = '' }: NoticeProps) {
  const style = STYLES[tone];
  const Icon = style.icon;
  return (
    <div
      role={tone === 'error' ? 'alert' : 'status'}
      className={`flex flex-col gap-3 rounded-[4px] border p-4 sm:flex-row sm:items-start ${style.box} ${className}`}
    >
      <Icon size={17} strokeWidth={1.9} className={`mt-0.5 shrink-0 ${style.iconClass}`} aria-hidden="true" />
      <div className="min-w-0 flex-1 text-sm leading-relaxed text-cream/85">
        {title ? <p className="font-semibold text-cream">{title}</p> : null}
        {children ? <div className={title ? 'mt-1' : ''}>{children}</div> : null}
      </div>
      {action ? <div className="flex shrink-0 flex-wrap gap-2">{action}</div> : null}
    </div>
  );
}
