import { Link } from 'react-router-dom';
import { ArrowLeft, Film } from 'lucide-react';

import { PageTransition } from '../components/Reveal';

export default function NotFoundPage() {
  return (
    <PageTransition>
      <section className="relative mx-auto flex min-h-[78vh] max-w-4xl flex-col items-center justify-center px-6 pb-20 pt-36 text-center">
        <p className="eyebrow flex items-center gap-2">
          <Film size={13} aria-hidden="true" /> Scene missing
        </p>
        <h1 className="poster-title mt-4 text-[clamp(4rem,14vw,10rem)] leading-[0.86] text-cream">
          CUT! <span className="gold-text">404.</span>
        </h1>
        <p className="mt-4 max-w-md text-[15px] leading-relaxed text-cream/70">
          This scene is not in the script. Head back to the lobby or step onto the live stage.
        </p>
        <div className="mt-8 flex flex-wrap justify-center gap-4">
          <Link to="/" className="btn-gold">
            <ArrowLeft size={15} aria-hidden="true" /> Back to home
          </Link>
          <Link to="/live" className="btn-ghost">
            Open the live stage
          </Link>
        </div>
      </section>
    </PageTransition>
  );
}
